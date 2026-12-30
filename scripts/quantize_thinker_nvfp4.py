#!/usr/bin/env python3
"""Offline Blackwell NVFP4 (FP4 E2M1 + block-16 FP8 E4M3 + FP32 reciprocal global scale) export for LLaDA3.0-Live Thinker MoE.

Quantizes 23 layers x 128 routed experts (gate_proj, up_proj, down_proj = 8,832 tensors).
Strictly preserves BiKDA *_conv1d_right (FP32), A_log/dt_bias/router (FP32), audio_encoder (BF16), shared_experts, embed & lm_head (BF16).
"""
import argparse
import json
import re
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from safetensors.torch import load_file, save_file
from nvfp4.triton_nvfp4 import quantize_to_nvfp4

EXPERT_RE = re.compile(
    r"^thinker\.language_model\.model\.layers\.(\d+)\.mlp\.experts\.(\d+)\.(gate_proj|up_proj|down_proj)\.weight$"
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Path to original LLaDA3.0-Live/thinker directory")
    parser.add_argument("--dst", type=Path, required=True, help="Output directory for Thinker NVFP4 checkpoint")
    parser.add_argument("--device", type=str, default="cuda", help="CUDA device for quantization (default: cuda)")
    args = parser.parse_args()

    t0 = time.perf_counter()
    args.dst.mkdir(parents=True, exist_ok=True)
    for item in args.src.iterdir():
        if item.is_file() and not item.name.endswith(".safetensors"):
            shutil.copy2(item, args.dst / item.name)

    print(f"[1/3] Loading {args.src / 'model.safetensors'} ...", flush=True)
    tensors = load_file(str(args.src / "model.safetensors"), device="cpu")

    out_tensors = {}
    orig_bytes = 0
    new_bytes = 0
    q_count = 0
    keep_count = 0
    errs = []
    underflow_blocks = 0

    print("[2/3] Quantizing 23 layers x 128 routed experts to NVFP4 on GPU ...", flush=True)
    for name, t in tensors.items():
        orig_bytes += t.numel() * t.element_size()
        if EXPERT_RE.match(name):
            w_gpu = t.to(args.device, non_blocking=True)
            packed, scale, gscale, err = quantize_to_nvfp4(w_gpu)
            blk_nz = w_gpu.float().view(w_gpu.shape[0], -1, 16).abs().amax(dim=-1) > 1e-8
            sc_zero = scale.float() == 0.0
            underflow_blocks += int((blk_nz & sc_zero).sum().item())

            base = name[: -len(".weight")]
            p_cpu = packed.cpu()
            s_cpu = scale.cpu()
            g_cpu = gscale.cpu().reshape(1)
            out_tensors[base + ".weight_packed"] = p_cpu
            out_tensors[base + ".weight_scale"] = s_cpu
            out_tensors[base + ".weight_global_scale"] = g_cpu
            new_bytes += (
                p_cpu.numel() * p_cpu.element_size()
                + s_cpu.numel() * s_cpu.element_size()
                + g_cpu.numel() * g_cpu.element_size()
            )
            q_count += 1
            errs.append(err)
        else:
            out_tensors[name] = t
            new_bytes += t.numel() * t.element_size()
            keep_count += 1

    print(f"[3/3] Saving {args.dst / 'model.safetensors'} ...", flush=True)
    save_file(out_tensors, str(args.dst / "model.safetensors"))

    hf_qcfg = {
        "producer": {"name": "OctoNode-Blackwell-NVFP4", "version": "1.0"},
        "quantization": {
            "quant_algo": "NVFP4",
            "group_size": 16,
            "scale_dtype": "float8_e4m3fn",
            "global_scale_kind": "reciprocal",
            "targets": ["thinker.language_model.model.layers.*.mlp.experts.*.{gate_proj,up_proj,down_proj}"],
            "ignore": [
                "thinker.audio_encoder.*",
                "*_conv1d_right*",
                "*A_log*",
                "*dt_bias*",
                "*mlp.gate*",
                "*shared_experts*",
                "*word_embeddings*",
                "*lm_head*",
            ],
        },
    }
    (args.dst / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, ensure_ascii=False, indent=2) + "\n")

    summary = {
        "base_model": "inclusionAI/LLaDA3.0-Live (thinker)",
        "quant_algo": "NVFP4",
        "quantized_expert_tensors": q_count,
        "preserved_tensors": keep_count,
        "underflow_blocks": underflow_blocks,
        "orig_gib": round(orig_bytes / (1024**3), 3),
        "quant_gib": round(new_bytes / (1024**3), 3),
        "saved_gib": round((orig_bytes - new_bytes) / (1024**3), 3),
        "mean_rel_l2_err_pct": round(100.0 * sum(errs) / max(len(errs), 1), 3),
        "max_rel_l2_err_pct": round(100.0 * max(errs) if errs else 0.0, 3),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }
    (args.dst / "quant_summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print("=== THINKER NVFP4 EXPORT SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
