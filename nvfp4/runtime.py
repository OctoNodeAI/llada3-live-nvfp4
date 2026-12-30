#!/usr/bin/env python3
"""Standard fused NVFP4 (W4A16) runtime loader for inclusionAI/LLaDA3.0-Live.

Environment-agnostic: requires only PyTorch + Triton + upstream inclusionAI/LLaDA3.0-Live (hf/).
Pass `repo_hf` or set `LLADA_REPO_HF` to point to the cloned upstream `LLaDA3.0-Live/hf` directory.
"""
import gc
import os
import sys
import time
from pathlib import Path
from typing import Optional, Union

import torch
from torch import nn
import triton
import triton.language as tl
from safetensors.torch import load_file

from .triton_nvfp4 import NVFP4Linear, _decode_fp4_e2m1


def ensure_upstream_hf(repo_hf: Optional[Union[str, Path]] = None) -> None:
    """Add upstream `inclusionAI/LLaDA3.0-Live/hf` to sys.path if provided."""
    candidate = repo_hf or os.getenv("LLADA_REPO_HF")
    if candidate:
        p = Path(candidate).expanduser().resolve()
        if str(p) not in sys.path:
            sys.path.insert(0, str(p))
        if p.parent.is_dir() and str(p.parent) not in sys.path:
            sys.path.insert(0, str(p.parent))


@triton.jit(do_not_specialize=["TOKENS"])
def _expert_gemm_nvfp4(
    X,
    W_PACKED,
    W_SCALE,
    INV_GSCALE,
    Y,
    ORDER,
    OFF,
    MIX,
    TILES,
    N: tl.constexpr,
    K: tl.constexpr,
    TOKENS,
    DIRECT: tl.constexpr,
    FIRST: tl.constexpr,
    SPLIT_GSCALE: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    row = tl.program_id(1)
    m = tl.program_id(2) * BM
    if DIRECT:
        expert = tl.load(ORDER + row)
        length = 1
        base = row
    else:
        if TILES is not None:
            if row >= tl.load(TILES):
                return
            tile = tl.load(TILES + 1 + row)
            expert, m = tile % 128, (tile // 128) * BM
        else:
            expert = row
        length = tl.load(OFF + expert)
        base = expert * TOKENS
    if m >= length:
        return

    i = m + tl.arange(0, BM)
    j = tl.program_id(0) * BN + tl.arange(0, BN)
    if DIRECT:
        pos = base + i
    else:
        pos = tl.load(ORDER + base + i, i < length, other=0)
    token = pos // 8 if FIRST else pos

    HALF_BK: tl.constexpr = BK // 2
    offs_hb = tl.arange(0, HALF_BK)
    acc = tl.full((BM, BN), 0.0, tl.float32)

    w_base = W_PACKED + (expert * N + j[:, None]) * (K // 2)
    s_base = W_SCALE + (expert * N + j[:, None]) * (K // 16)

    for k_blk in range(K // BK):
        k0 = k_blk * BK
        wb = tl.load(w_base + (k0 // 2) + offs_hb[None, :])
        w_lo = _decode_fp4_e2m1(wb & 0x0F)
        w_hi = _decode_fp4_e2m1((wb >> 4) & 0x0F)
        s_idx = (k0 // 16) + (offs_hb // 8)
        sc = tl.load(s_base + s_idx[None, :]).to(tl.float32)
        w_lo_f = (w_lo * sc).to(tl.bfloat16)
        w_hi_f = (w_hi * sc).to(tl.bfloat16)

        x_lo = tl.load(X + token[:, None] * K + k0 + offs_hb[None, :] * 2, i[:, None] < length, other=0.0).to(tl.bfloat16)
        x_hi = tl.load(X + token[:, None] * K + k0 + offs_hb[None, :] * 2 + 1, i[:, None] < length, other=0.0).to(tl.bfloat16)

        acc = tl.dot(x_lo, tl.trans(w_lo_f), acc)
        acc = tl.dot(x_hi, tl.trans(w_hi_f), acc)

    if SPLIT_GSCALE:
        g_gate = tl.load(INV_GSCALE + expert * 2)
        g_up = tl.load(INV_GSCALE + expert * 2 + 1)
        inv_g = tl.where(j < (N // 2), g_gate, g_up)
        acc = acc * inv_g[None, :]
    else:
        inv_g = tl.load(INV_GSCALE + expert)
        acc = acc * inv_g

    if MIX is not None:
        prob = tl.load(MIX + pos, i < length, other=0.0)
        acc = acc * prob[:, None]
    tl.store(Y + pos[:, None] * N + j[None, :], acc, i[:, None] < length)


def project_nvfp4(x, w_packed, w_scale, inv_gscale, order, offsets, tokens, first, split_gscale, mix=None, tiles=None):
    n = w_packed.shape[1]
    k = w_packed.shape[2] * 2
    out = x.new_empty((tokens * 8, n))
    bn = 64 if tokens > 1 else 32
    grid = (n // bn, 8 if tokens == 1 else 128, triton.cdiv(tokens, 16))
    if tiles is not None:
        grid = (n // bn, tiles.numel() - 1, 1)
    _expert_gemm_nvfp4[grid](
        x,
        w_packed,
        w_scale,
        inv_gscale,
        out,
        order,
        offsets,
        mix,
        tiles,
        n,
        k,
        tokens,
        tokens == 1,
        first,
        split_gscale,
        16,
        bn,
        64,
        num_warps=2,
        num_stages=2,
    )
    return out


def _make_nvfp4_experts_cls(exp_mod):
    class NVFP4Experts:
        def __init__(self, mlp):
            self.router_weight = mlp.gate.weight.float()
            self.expert_bias = mlp.gate.expert_bias.float()
            self.shared_experts = exp_mod.Dense(mlp.shared_experts)
            self.w13_packed = mlp._nvfp4_w13_packed
            self.w13_scale = mlp._nvfp4_w13_scale
            self.w13_inv_gscale = mlp._nvfp4_w13_inv_gscale
            self.w2_packed = mlp._nvfp4_w2_packed
            self.w2_scale = mlp._nvfp4_w2_scale
            self.w2_inv_gscale = mlp._nvfp4_w2_inv_gscale

        def __call__(self, x):
            logits = x.new_empty((x.size(0), 128), dtype=torch.float32)
            exp_mod._router[(x.size(0), 32)](x, self.router_weight, logits, num_warps=8)
            order, offsets, mix = exp_mod.route(logits, self.expert_bias)
            t = x.size(0)
            tiles = None
            if t >= 256:
                tiles = offsets.new_empty(1 + triton.cdiv(8 * t, 16) + 127)
                exp_mod._tile_schedule[(128,)](offsets, tiles, triton.next_power_of_2(triton.cdiv(t, 16)), num_warps=1)
            h = exp_mod.swiglu(
                project_nvfp4(x, self.w13_packed, self.w13_scale, self.w13_inv_gscale, order, offsets, t, True, True, tiles=tiles)
            )
            routed = project_nvfp4(h, self.w2_packed, self.w2_scale, self.w2_inv_gscale, order, offsets, t, False, False, mix, tiles)
            out = torch.empty_like(x)
            exp_mod._reduce[(t, 12)](routed, self.shared_experts(x), out, 128, num_warps=4)
            return out

    return NVFP4Experts


def load_thinker_nvfp4(
    thinker_nvfp4_dir: Union[str, Path],
    repo_hf: Optional[Union[str, Path]] = None,
    device: str = "cuda",
):
    """Load Thinker directly from an NVFP4 safetensors checkpoint without materializing BF16 experts."""
    ensure_upstream_hf(repo_hf)
    from llada_live_thinker import LLaDA3LiveConfig, LLaDA3LiveForConditionalGeneration
    from llada_live_thinker import experts_llada_live as exp_mod
    from llada_live_thinker import modeling_llada_live_cuda as cuda_mod

    t0 = time.perf_counter()
    thinker_dir = Path(thinker_nvfp4_dir)
    cfg = LLaDA3LiveConfig.from_pretrained(thinker_dir, local_files_only=True)
    with torch.device("meta"):
        model = LLaDA3LiveForConditionalGeneration(cfg)

    sd = load_file(str(thinker_dir / "model.safetensors"), device="cpu")
    non_expert_sd = {k: v for k, v in sd.items() if ".mlp.experts." not in k}

    model.load_state_dict(non_expert_sd, strict=False, assign=True)
    for name, p in list(model.named_parameters()):
        if not p.is_meta:
            parts = name.split(".")
            mod = model
            for part in parts[:-1]:
                mod = getattr(mod, part)
            mod._parameters[parts[-1]] = nn.Parameter(p.to(device), requires_grad=False)
    for name, b in list(model.named_buffers()):
        if not b.is_meta:
            parts = name.split(".")
            mod = model
            for part in parts[:-1]:
                mod = getattr(mod, part)
            mod._buffers[parts[-1]] = b.to(device)

    layers = model.thinker.language_model.model.layers
    for li in range(1, len(layers)):
        mlp = layers[li].mlp
        pref = f"thinker.language_model.model.layers.{li}.mlp.experts"
        w13_p = torch.empty((128, 1024, 768), dtype=torch.uint8, device=device)
        w13_s = torch.empty((128, 1024, 96), dtype=torch.float8_e4m3fn, device=device)
        w13_g = torch.empty((128, 2), dtype=torch.float32, device=device)
        w2_p = torch.empty((128, 1536, 256), dtype=torch.uint8, device=device)
        w2_s = torch.empty((128, 1536, 32), dtype=torch.float8_e4m3fn, device=device)
        w2_g = torch.empty((128,), dtype=torch.float32, device=device)
        for e in range(128):
            gp = f"{pref}.{e}.gate_proj"
            up = f"{pref}.{e}.up_proj"
            dp = f"{pref}.{e}.down_proj"
            w13_p[e, :512].copy_(sd[gp + ".weight_packed"], non_blocking=True)
            w13_p[e, 512:].copy_(sd[up + ".weight_packed"], non_blocking=True)
            w13_s[e, :512].copy_(sd[gp + ".weight_scale"], non_blocking=True)
            w13_s[e, 512:].copy_(sd[up + ".weight_scale"], non_blocking=True)
            w13_g[e, 0] = 1.0 / sd[gp + ".weight_global_scale"].item()
            w13_g[e, 1] = 1.0 / sd[up + ".weight_global_scale"].item()
            w2_p[e].copy_(sd[dp + ".weight_packed"], non_blocking=True)
            w2_s[e].copy_(sd[dp + ".weight_scale"], non_blocking=True)
            w2_g[e] = 1.0 / sd[dp + ".weight_global_scale"].item()
        mlp._nvfp4_w13_packed = w13_p
        mlp._nvfp4_w13_scale = w13_s
        mlp._nvfp4_w13_inv_gscale = w13_g
        mlp._nvfp4_w2_packed = w2_p
        mlp._nvfp4_w2_scale = w2_s
        mlp._nvfp4_w2_inv_gscale = w2_g
        mlp.experts = nn.ModuleList()

    cuda_mod.Experts = _make_nvfp4_experts_cls(exp_mod)
    torch.cuda.synchronize()
    del sd, non_expert_sd
    gc.collect()
    model.eval()
    print(
        f"[nvfp4] Thinker loaded in {time.perf_counter()-t0:.1f}s "
        f"| GPU alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB",
        flush=True,
    )
    return model


def load_talker_nvfp4(
    talker_dir: Union[str, Path],
    repo_hf: Optional[Union[str, Path]] = None,
    device: str = "cuda",
    prewarm_language: Optional[str] = "chinese",
):
    """Load Talker with 28L backbone + 114 Acoustic MTP layers in fused Triton NVFP4 (Code2Wav strictly FP32).

    Supports both:
      - Offline NVFP4 Talker checkpoint (containing `*.weight_packed` / `*.weight_scale` / `*.weight_global_scale`)
      - Original BF16 Talker checkpoint (quantized on the fly to NVFP4 at load time)
    """
    ensure_upstream_hf(repo_hf)
    from llada_live_tts import LLaDA3LiveTalker

    t0 = time.perf_counter()
    tdir = Path(talker_dir)
    is_offline_nvfp4 = (tdir / "hf_quant_config.json").exists()

    if is_offline_nvfp4:
        # Load pre-quantized NVFP4 safetensors directly and share GPU NVFP4Linear across all Talker stages
        raw_sd = load_file(str(tdir / "model.safetensors"), device="cpu")
        nvfp4_bases = sorted(k[:-len(".weight_packed")] for k in raw_sd if k.endswith(".weight_packed"))
        talker = LLaDA3LiveTalker.from_pretrained(tdir)

        # Build NVFP4Linear modules once on GPU and index by both full key and stage-stripped key
        shared_nvfp4 = {}
        n_t, n_a = 0, 0
        for base in nvfp4_bases:
            packed = raw_sd[base + ".weight_packed"].to(device)
            scale = raw_sd[base + ".weight_scale"].to(device)
            gscale = raw_sd[base + ".weight_global_scale"].to(device)
            qlin = NVFP4Linear(packed, scale, gscale)
            shared_nvfp4[base.replace(".", "__")] = qlin
            for pref in ("talker.", "mtp."):
                if base.startswith(pref):
                    shared_nvfp4[base[len(pref):].replace(".", "__")] = qlin
            if base.startswith("talker.model.layers."):
                n_t += 1
            else:
                n_a += 1

        for stage in talker.rt.stages.values():
            mod = stage.module
            # Drop any raw packed/scale buffers that LLaDA3LiveTalker registered on stage modules
            for bname in list(mod._buffers.keys()):
                if bname.endswith(("__weight_packed", "__weight_scale", "__weight_global_scale")):
                    del mod._buffers[bname]
            mod._nvfp4_map = shared_nvfp4
            orig_linear = mod.linear

            def _make_patched(m, orig_fn):
                def patched_linear(x, name, bias=False):
                    key = name.replace(".", "__")
                    qlin = m._nvfp4_map.get(key)
                    if qlin is not None and not bias:
                        return qlin(x)
                    return orig_fn(x, name, bias=bias)
                return patched_linear

            mod.linear = _make_patched(mod, orig_linear)
        del raw_sd
    else:
        talker = LLaDA3LiveTalker.from_pretrained(tdir)

        def _patch_online(mod: nn.Module, pred):
            q_linears = nn.ModuleDict()
            to_del = []
            for bname, buf in list(mod.named_buffers()):
                if not bname.endswith("__weight"):
                    continue
                orig_name = bname[:-len("__weight")].replace("__", ".")
                if not pred(orig_name) or buf.ndim != 2 or buf.shape[1] % 16 != 0:
                    continue
                qlin, _ = NVFP4Linear.from_weight(buf)
                q_linears[orig_name.replace(".", "__")] = qlin
                to_del.append(bname)
            for bname in to_del:
                del mod._buffers[bname]
            mod._nvfp4_linears = q_linears
            orig_linear = mod.linear

            def patched_linear(x, name, bias=False):
                key = name.replace(".", "__")
                if key in mod._nvfp4_linears and not bias:
                    return mod._nvfp4_linears[key](x)
                return orig_linear(x, name, bias=bias)

            mod.linear = patched_linear
            return len(q_linears)

        n_t = _patch_online(talker.rt.stages["talker"].module, lambda n: n.startswith("model.layers."))
        n_a = _patch_online(
            talker.rt.stages["acoustic"].module,
            lambda n: ("shared." in n or "residual." in n)
            and "speech_decoder" not in n
            and "head" not in n
            and "embedding" not in n,
        )

    gc.collect()
    torch.cuda.empty_cache()
    if prewarm_language:
        talker.prewarm(language=prewarm_language)
    print(
        f"[nvfp4] Talker loaded ({n_t} talker + {n_a} mtp NVFP4, Code2Wav FP32) in {time.perf_counter()-t0:.1f}s "
        f"| Total GPU alloc={torch.cuda.memory_allocated()/(1024**3):.2f} GiB",
        flush=True,
    )
    return talker
