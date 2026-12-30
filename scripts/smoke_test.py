#!/usr/bin/env python3
"""End-to-end offline duplex + TTS smoke test and benchmark for LLaDA3.0-Live-NVFP4."""
import argparse
import json
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np
import soundfile as sf
import torch

from nvfp4.runtime import ensure_upstream_hf, load_talker_nvfp4, load_thinker_nvfp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", type=Path, required=True, help="Root directory containing thinker/ and talker/")
    parser.add_argument("--thinker-dir", type=Path, default=None, help="Optional override path for Thinker NVFP4 dir")
    parser.add_argument("--talker-dir", type=Path, default=None, help="Optional override path for Talker dir")
    parser.add_argument("--repo-hf", type=Path, required=True, help="Path to cloned upstream inclusionAI/LLaDA3.0-Live/hf")
    parser.add_argument("--mode", choices=("ar", "self_spec"), default="ar")
    parser.add_argument("--out-wav", type=Path, default=Path("smoke_reply_nvfp4.wav"))
    args = parser.parse_args()

    ensure_upstream_hf(args.repo_hf)
    from hf_duplex import SAMPLES, load_tokenizer

    thinker_dir = args.thinker_dir or (args.model_dir / "thinker")
    talker_dir = args.talker_dir or (args.model_dir / "talker")

    t0 = time.perf_counter()
    tokenizer = load_tokenizer(thinker_dir)
    model = load_thinker_nvfp4(thinker_dir, repo_hf=args.repo_hf)
    talker = load_talker_nvfp4(talker_dir, repo_hf=args.repo_hf)
    load_s = round(time.perf_counter() - t0, 2)
    alloc_gib = round(torch.cuda.memory_allocated() / (1024**3), 2)

    # Synthesize a bilingual test prompt with Talker (24k -> 16k)
    prompt_text = "你好，请用简短的中文介绍一下你自己，并说明你支持哪些实时语音能力。"
    pcm24_chunks = [c.reshape(-1) for c in talker.synthesize_stream([prompt_text], language="chinese")]
    pcm24 = np.concatenate(pcm24_chunks).astype(np.float32)
    # Simple linear resample 24k -> 16k for standalone zero-extra-dep smoke test
    n16 = int(round(pcm24.size * 16000 / 24000))
    pcm16k = np.interp(np.linspace(0, pcm24.size - 1, n16), np.arange(pcm24.size), pcm24).astype(np.float32)
    # Append 4.0s trailing silence so Thinker finishes full response
    wave_in = np.concatenate([pcm16k, np.zeros(16000 * 4, dtype=np.float32)])

    cfg = json.loads((thinker_dir / "config.json").read_text())["duplex"]
    step_ms = []
    proto_errors = 0
    reply_pieces = []

    with model.new_duplex_session(tokenizer, system_prompt=cfg["system_prompt"], mode=args.mode, sampling="greedy") as call:
        for pos in range(0, wave_in.size, SAMPLES):
            chunk = wave_in[pos : pos + SAMPLES]
            if chunk.size < SAMPLES:
                chunk = np.pad(chunk, (0, SAMPLES - chunk.size))
            ts = time.perf_counter()
            ev = call.step(chunk)
            dt = (time.perf_counter() - ts) * 1000.0
            step_ms.append(dt)
            proto_errors += len(ev.get("protocol_errors", []))
            if ev.get("text"):
                reply_pieces.append(ev["text"])

    reply_text = "".join(reply_pieces).strip()
    steady = step_ms[1:] if len(step_ms) > 1 else step_ms
    s_sorted = sorted(steady)
    p95 = s_sorted[min(len(s_sorted) - 1, int(len(s_sorted) * 0.95))]

    # Benchmark Talker streaming frame latency on the generated reply
    t_frames = []
    out_chunks = []
    tts_text = reply_text or "你好，我是实时全双工语音助手，支持边听边说和随时打断。"
    stream = talker.synthesize_stream([tts_text], language="chinese")
    while True:
        ts = time.perf_counter()
        pcm = next(stream, None)
        dt = (time.perf_counter() - ts) * 1000.0
        if pcm is None:
            break
        t_frames.append(dt)
        out_chunks.append(pcm.reshape(-1))
    if out_chunks:
        sf.write(str(args.out_wav), np.concatenate(out_chunks), 24000)

    tf_sorted = sorted(t_frames)
    tf_p95 = tf_sorted[min(len(tf_sorted) - 1, int(len(tf_sorted) * 0.95))] if tf_sorted else 0.0

    report = {
        "mode": args.mode,
        "load_seconds": load_s,
        "gpu_alloc_gib": alloc_gib,
        "thinker_steps": len(steady),
        "thinker_mean_ms": round(sum(steady) / max(len(steady), 1), 1),
        "thinker_p95_ms": round(p95, 1),
        "thinker_rtf": round((sum(steady) / max(len(steady), 1)) / 400.0, 3),
        "thinker_late_over_400ms": sum(1 for x in steady if x > 400.0),
        "protocol_errors": proto_errors,
        "talker_frames": len(t_frames),
        "talker_mean_ms": round(sum(t_frames) / max(len(t_frames), 1), 1),
        "talker_p95_ms": round(tf_p95, 1),
        "talker_rtf": round((sum(t_frames) / max(len(t_frames), 1)) / 80.0, 3),
        "reply_text": reply_text,
        "out_wav": str(args.out_wav),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
