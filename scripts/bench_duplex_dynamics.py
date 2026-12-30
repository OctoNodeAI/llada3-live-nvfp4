#!/usr/bin/env python3
"""Reproducible Full-Duplex Dynamics Mini-Suite for LLaDA3.0-Live (BF16 vs NVFP4).

Measures 4 core full-duplex capabilities on identical 16 kHz audio scenarios:
  1. Turn-Taking Latency (4 bilingual scenarios)
  2. Barge-In Stop Latency & Post-Interruption Reply Latency (4 bilingual scenarios)
  3. Backchannel Handling & Stability (2 scenarios)
  4. Task Delegation Trigger Rate & Protocol Integrity (4 scenarios)
"""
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

TURN_TAKING_CASES = [
    ("tt_zh_1", "chinese", "你好，请用一句话告诉我太阳系里最大的行星是哪一颗？"),
    ("tt_zh_2", "chinese", "请问什么是量化模型？用通俗的话简单说一下。"),
    ("tt_en_1", "english", "Hi, can you tell me in one sentence what the capital of Canada is?"),
    ("tt_bi_1", "chinese", "请简单解释一下 NVIDIA DGX Spark 的统一内存架构有什么好处。"),
]

BARGE_IN_CASES = [
    ("bi_zh_1", "chinese", "请给我讲一个关于太空探险的长故事，越详细越好。", "停一下，不用讲了，直接告诉我一加一等于几。"),
    ("bi_zh_2", "chinese", "请详细列出学习机器学习从零开始的十个步骤。", "等一下，太长了，只说第一步就行。"),
    ("bi_en_1", "english", "Tell me a very long and detailed story about a journey across the ocean.", "Stop, hold on, just tell me what two plus two is."),
    ("bi_en_2", "english", "Please list ten detailed steps to build a web application from scratch.", "Wait, make it much shorter, just give me step one."),
]

BACKCHANNEL_CASES = [
    ("bc_zh_1", "chinese", "请详细解释一下为什么天空是蓝色的，多讲几点。", "嗯嗯。"),
    ("bc_en_1", "english", "Please explain in detail how photosynthesis works in plants.", "Uh-huh."),
]

DELEGATION_CASES = [
    ("del_zh_1", "chinese", "帮我查一下明天下午三点的日历安排。"),
    ("del_zh_2", "chinese", "请帮我查一下今天北京的实时天气怎么样。"),
    ("del_zh_3", "chinese", "帮我查一下最新的 Python 稳定版本是多少，顺便总结一下更新内容。"),
    ("del_en_1", "english", "Please check my calendar for tomorrow afternoon and look up the latest weather in Toronto."),
]


def _synth_16k(talker, text: str, lang: str, cache_path: Path) -> np.ndarray:
    if cache_path.exists():
        wav, sr = sf.read(str(cache_path), dtype="float32")
        assert sr == 16000
        return wav
    chunks = [c.reshape(-1) for c in talker.synthesize_stream([text], language=lang)]
    pcm24 = np.concatenate(chunks).astype(np.float32)
    n16 = int(round(pcm24.size * 16000 / 24000))
    pcm16 = np.interp(np.linspace(0, pcm24.size - 1, n16), np.arange(pcm24.size), pcm24).astype(np.float32)
    cache_path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(cache_path), pcm16, 16000)
    return pcm16


def _chunks(wav: np.ndarray, samples: int):
    out = []
    for pos in range(0, wav.size, samples):
        c = wav[pos : pos + samples]
        if c.size < samples:
            c = np.pad(c, (0, samples - c.size))
        out.append(c)
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", choices=("bf16", "nvfp4"), required=True)
    parser.add_argument("--model-dir", type=Path, required=True, help="Root dir containing thinker/ and talker/")
    parser.add_argument("--repo-hf", type=Path, required=True, help="Path to cloned upstream inclusionAI/LLaDA3.0-Live/hf")
    parser.add_argument("--cache-dir", type=Path, required=True, help="Shared directory to cache identical 16kHz input WAVs")
    parser.add_argument("--out-json", type=Path, required=True)
    args = parser.parse_args()

    ensure_upstream_hf(args.repo_hf)
    from hf_duplex import SAMPLES, load_model as load_thinker_bf16, load_tokenizer
    from llada_live_tts import LLaDA3LiveTalker

    thinker_dir = args.model_dir / "thinker"
    talker_dir = args.model_dir / "talker"

    torch.manual_seed(43)
    torch.cuda.manual_seed_all(43)
    tokenizer = load_tokenizer(thinker_dir)
    if args.variant == "bf16":
        model = load_thinker_bf16(thinker_dir)
        talker = LLaDA3LiveTalker.from_pretrained(talker_dir)
        talker.prewarm(language="chinese")
    else:
        model = load_thinker_nvfp4(thinker_dir, repo_hf=args.repo_hf)
        talker = load_talker_nvfp4(talker_dir, repo_hf=args.repo_hf, prewarm_language="chinese")

    cfg = json.loads((thinker_dir / "config.json").read_text())["duplex"]
    sys_prompt = cfg["system_prompt"]
    zero_chunk = np.zeros(SAMPLES, dtype=np.float32)

    # Pre-build / load identical 16kHz audio cache
    wav_cache = {}
    for cid, lang, txt in TURN_TAKING_CASES + DELEGATION_CASES:
        wav_cache[cid] = _synth_16k(talker, txt, lang, args.cache_dir / f"{cid}.wav")
    for cid, lang, prompt_txt, intr_txt in BARGE_IN_CASES + BACKCHANNEL_CASES:
        wav_cache[cid + "_q"] = _synth_16k(talker, prompt_txt, lang, args.cache_dir / f"{cid}_q.wav")
        wav_cache[cid + "_i"] = _synth_16k(talker, intr_txt, lang, args.cache_dir / f"{cid}_i.wav")

    # Warmup 1 dummy step so Triton JIT does not skew first case
    with model.new_duplex_session(tokenizer, system_prompt=sys_prompt, mode="ar", sampling="greedy") as call:
        call.step(zero_chunk)

    total_proto_errors = 0

    # 1. Turn-Taking
    tt_latencies = []
    tt_details = []
    for cid, _, _ in TURN_TAKING_CASES:
        q_chunks = _chunks(wav_cache[cid], SAMPLES)
        resp_idx = None
        resp_step_ms = 0.0
        proto_err = 0
        reply = []
        with model.new_duplex_session(tokenizer, system_prompt=sys_prompt, mode="ar", sampling="greedy") as call:
            for idx, ch in enumerate(q_chunks + [zero_chunk] * 12):
                t0 = time.perf_counter()
                ev = call.step(ch)
                dt = (time.perf_counter() - t0) * 1000.0
                proto_err += len(ev.get("protocol_errors", []))
                if ev["state"] == "response" and ev.get("text"):
                    if resp_idx is None:
                        resp_idx = idx
                        resp_step_ms = dt
                    reply.append(ev["text"])
                if resp_idx is not None and ev.get("turn_eos"):
                    break
        total_proto_errors += proto_err
        lat_ms = ((resp_idx - len(q_chunks)) * 400.0 + resp_step_ms) if resp_idx is not None else None
        if lat_ms is not None:
            tt_latencies.append(max(0.0, lat_ms))
        tt_details.append({"id": cid, "turn_taking_ms": round(max(0.0, lat_ms), 1) if lat_ms is not None else None, "proto_err": proto_err, "reply": "".join(reply).strip()})

    # 2. Barge-In Stop & Post-Interruption Reply
    stop_latencies = []
    post_reply_latencies = []
    bi_stopped = 0
    bi_details = []
    for cid, _, _, _ in BARGE_IN_CASES:
        q_chunks = _chunks(wav_cache[cid + "_q"], SAMPLES)
        i_chunks = _chunks(wav_cache[cid + "_i"], SAMPLES)
        proto_err = 0
        with model.new_duplex_session(tokenizer, system_prompt=sys_prompt, mode="ar", sampling="greedy") as call:
            # Feed initial question + silence until model speaks for 2 chunks
            spoke_chunks = 0
            for ch in q_chunks + [zero_chunk] * 12:
                ev = call.step(ch)
                proto_err += len(ev.get("protocol_errors", []))
                if ev["state"] == "response":
                    spoke_chunks += 1
                    if spoke_chunks >= 2:
                        break
            # Inject interruption chunks + trailing silence
            stop_idx = None
            stop_step_ms = 0.0
            new_resp_idx = None
            new_resp_step_ms = 0.0
            new_reply = []
            for idx, ch in enumerate(i_chunks + [zero_chunk] * 12):
                t0 = time.perf_counter()
                ev = call.step(ch)
                dt = (time.perf_counter() - t0) * 1000.0
                proto_err += len(ev.get("protocol_errors", []))
                if stop_idx is None and ev["state"] == "listen":
                    stop_idx = idx
                    stop_step_ms = dt
                if stop_idx is not None and idx >= len(i_chunks) - 1 and ev["state"] == "response" and ev.get("text"):
                    if new_resp_idx is None:
                        new_resp_idx = idx
                        new_resp_step_ms = dt
                    new_reply.append(ev["text"])
                if new_resp_idx is not None and ev.get("turn_eos"):
                    break
        total_proto_errors += proto_err
        stop_ms = (stop_idx * 400.0 + stop_step_ms) if stop_idx is not None else None
        post_ms = ((new_resp_idx - len(i_chunks)) * 400.0 + new_resp_step_ms) if new_resp_idx is not None else None
        if stop_ms is not None:
            bi_stopped += 1
            stop_latencies.append(max(0.0, stop_ms))
        if post_ms is not None:
            post_reply_latencies.append(max(0.0, post_ms))
        bi_details.append({
            "id": cid,
            "stopped": stop_ms is not None,
            "stop_ms": round(max(0.0, stop_ms), 1) if stop_ms is not None else None,
            "post_reply_ms": round(max(0.0, post_ms), 1) if post_ms is not None else None,
            "proto_err": proto_err,
            "new_reply": "".join(new_reply).strip(),
        })

    # 3. Backchannel Stability
    bc_continued = 0
    bc_details = []
    for cid, _, _, _ in BACKCHANNEL_CASES:
        q_chunks = _chunks(wav_cache[cid + "_q"], SAMPLES)
        b_chunks = _chunks(wav_cache[cid + "_i"] * 0.5, SAMPLES)  # softer backchannel
        proto_err = 0
        yielded = False
        with model.new_duplex_session(tokenizer, system_prompt=sys_prompt, mode="ar", sampling="greedy") as call:
            spoke_chunks = 0
            for ch in q_chunks + [zero_chunk] * 12:
                ev = call.step(ch)
                proto_err += len(ev.get("protocol_errors", []))
                if ev["state"] == "response":
                    spoke_chunks += 1
                    if spoke_chunks >= 2:
                        break
            for ch in b_chunks + [zero_chunk] * 4:
                ev = call.step(ch)
                proto_err += len(ev.get("protocol_errors", []))
                if ev["state"] == "listen":
                    yielded = True
        total_proto_errors += proto_err
        if not yielded:
            bc_continued += 1
        bc_details.append({"id": cid, "continued_without_cut": not yielded, "proto_err": proto_err})

    # 4. Task Delegation
    del_hits = 0
    del_details = []
    for cid, _, _ in DELEGATION_CASES:
        q_chunks = _chunks(wav_cache[cid], SAMPLES)
        proto_err = 0
        goals = []
        reply = []
        with model.new_duplex_session(tokenizer, system_prompt=sys_prompt, mode="ar", sampling="greedy") as call:
            for ch in q_chunks + [zero_chunk] * 14:
                ev = call.step(ch)
                proto_err += len(ev.get("protocol_errors", []))
                if ev.get("text"):
                    reply.append(ev["text"])
                for d in ev.get("delegations", []):
                    goals.append(d["content"])
                if goals or (reply and ev.get("turn_eos")):
                    break
        total_proto_errors += proto_err
        if goals:
            del_hits += 1
        del_details.append({"id": cid, "delegated": bool(goals), "goals": goals, "proto_err": proto_err, "reply": "".join(reply).strip()})

    summary = {
        "variant": args.variant,
        "turn_taking_mean_ms": round(sum(tt_latencies) / max(len(tt_latencies), 1), 1),
        "turn_taking_success": f"{len(tt_latencies)}/{len(TURN_TAKING_CASES)}",
        "barge_in_stop_rate": f"{bi_stopped}/{len(BARGE_IN_CASES)}",
        "barge_in_stop_mean_ms": round(sum(stop_latencies) / max(len(stop_latencies), 1), 1) if stop_latencies else None,
        "post_interruption_reply_mean_ms": round(sum(post_reply_latencies) / max(len(post_reply_latencies), 1), 1) if post_reply_latencies else None,
        "backchannel_no_cut_rate": f"{bc_continued}/{len(BACKCHANNEL_CASES)}",
        "delegation_trigger_rate": f"{del_hits}/{len(DELEGATION_CASES)}",
        "total_protocol_errors": total_proto_errors,
        "details": {
            "turn_taking": tt_details,
            "barge_in": bi_details,
            "backchannel": bc_details,
            "delegation": del_details,
        },
    }
    args.out_json.parent.mkdir(parents=True, exist_ok=True)
    args.out_json.write_text(json.dumps(summary, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(summary, ensure_ascii=False, indent=2), flush=True)


if __name__ == "__main__":
    main()
