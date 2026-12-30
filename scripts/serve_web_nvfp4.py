#!/usr/bin/env python3
"""Drop-in NVFP4 launcher for the official inclusionAI/LLaDA3.0-Live full-duplex web demo (hf/serve_web.py)."""
import argparse
import asyncio
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from nvfp4.runtime import ensure_upstream_hf, load_talker_nvfp4, load_thinker_nvfp4


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-root", type=Path, required=True, help="Root dir containing thinker/ and talker/")
    parser.add_argument("--repo-hf", type=Path, required=True, help="Path to cloned upstream inclusionAI/LLaDA3.0-Live/hf")
    parser.add_argument("--sample", type=Path, default=None, help="Optional public WAV for replay and echo testing")
    parser.add_argument("--port", type=int, default=18884)
    parser.add_argument("--mode", choices=("ar", "self_spec"), default="ar")
    parser.add_argument("--sampling", choices=("greedy", "rejection"), default="greedy")
    args = parser.parse_args()

    if args.sampling == "rejection" and args.mode != "self_spec":
        parser.error("Use --mode self_spec for rejection sampling")

    ensure_upstream_hf(args.repo_hf)
    import hf_duplex
    import llada_live_tts
    import serve_web

    # Patch upstream loaders to use fused Triton NVFP4 runtime
    hf_duplex.load_model = lambda path, **kw: load_thinker_nvfp4(path, repo_hf=args.repo_hf)
    serve_web.load_model = hf_duplex.load_model
    llada_live_tts.LLaDA3LiveTalker.from_pretrained_orig = llada_live_tts.LLaDA3LiveTalker.from_pretrained

    def _nvfp4_talker_loader(path):
        # Restore original during internal call, then apply NVFP4 runtime
        llada_live_tts.LLaDA3LiveTalker.from_pretrained = llada_live_tts.LLaDA3LiveTalker.from_pretrained_orig
        try:
            return load_talker_nvfp4(path, repo_hf=args.repo_hf)
        finally:
            llada_live_tts.LLaDA3LiveTalker.from_pretrained = _nvfp4_talker_loader

    llada_live_tts.LLaDA3LiveTalker.from_pretrained = _nvfp4_talker_loader
    serve_web.LLaDA3LiveTalker = llada_live_tts.LLaDA3LiveTalker

    asyncio.run(serve_web.main(args))


if __name__ == "__main__":
    main()
