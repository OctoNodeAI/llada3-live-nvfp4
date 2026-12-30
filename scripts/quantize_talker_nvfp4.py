#!/usr/bin/env python3
"""Offline Blackwell NVFP4 export for LLaDA3.0-Live Talker (28L backbone + 114 Acoustic MTP layers).

Strictly preserves Code2Wav vocoder (speech_decoder) in FP32, plus embeddings, norms, feedback, and output heads.
"""
import argparse
import json
import shutil
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import torch
from safetensors.torch import load_file, save_file
from nvfp4.triton_nvfp4 import quantize_to_nvfp4


def is_talker_quant_target(name: str, tensor: torch.Tensor) -> bool:
    if not name.endswith(".weight") or tensor.ndim != 2 or tensor.shape[1] % 16 != 0:
        return False
    base = name[: -len(".weight")]
    if any(k in base for k in ("speech_decoder", "head", "embedding", "norm", "feedback")):
        return False
    if base.startswith("talker.model.layers.") or base.startswith("model.layers."):
        return True
    if base.startswith("mtp.shared.") or base.startswith("mtp.residual."):
        return True
    return False


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--src", type=Path, required=True, help="Path to original LLaDA3.0-Live/talker directory")
    parser.add_argument("--dst", type=Path, required=True, help="Output directory for Talker NVFP4 checkpoint")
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

    print("[2/3] Quantizing Talker 28L backbone + Acoustic MTP linear layers to NVFP4 ...", flush=True)
    for name, t in tensors.items():
        orig_bytes += t.numel() * t.element_size()
        if is_talker_quant_target(name, t):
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
            "targets": ["talker.model.layers.*", "mtp.shared.*", "mtp.residual.*"],
            "ignore": ["*speech_decoder*", "*head*", "*embedding*", "*norm*", "*feedback*"],
        },
    }
    (args.dst / "hf_quant_config.json").write_text(json.dumps(hf_qcfg, ensure_ascii=False, indent=2) + "\n")

    summary = {
        "base_model": "inclusionAI/LLaDA3.0-Live (talker)",
        "quant_algo": "NVFP4",
        "quantized_tensors": q_count,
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
    print("=== TALKER NVFP4 EXPORT SUMMARY ===")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
