<div align="center">

# LLaDA3.0-Live · NVFP4 Quantization & Fused Triton Runtime

**Blackwell-compliant NVFP4 (`W4A16`) mixed-precision quantization scripts and fused register-dequant Triton GEMV / MoE runtime for [`inclusionAI/LLaDA3.0-Live`](https://huggingface.co/inclusionAI/LLaDA3.0-Live) on NVIDIA DGX Spark (`GB10 / SM121`) and standard CUDA GPUs.**  
**`8.85 GiB` Disk (-57.0%) · `9.91 GiB` GPU (-62.4%) · `31.7 ms` Talker `P50` (`1.63×` faster) · `64.2 ms` Thinker `P50` (`1.24×` faster) · `0` Protocol Errors**

[![Pre-Quantized Weights](https://img.shields.io/badge/Hugging_Face-NVFP4_Weights_(8.85_GiB)-F59E0B?style=flat-square&logo=huggingface&logoColor=white)](https://huggingface.co/OctoNodeAI/LLaDA3.0-Live-NVFP4)
[![Platform](https://img.shields.io/badge/Platform-NVIDIA_GB10_(SM121)_%26_CUDA-76B900?style=flat-square&logo=nvidia&logoColor=white)](#dgx-spark-gb10--aarch64-recipe)
[![Kernel](https://img.shields.io/badge/Triton_W4A16-37.5_%CE%BCs_(5.8%C3%97_FP32)-087DFF?style=flat-square)](#benchmarks-gb10-dedicated-single-gpu)
[![GPU Memory](https://img.shields.io/badge/GPU_Alloc-9.91_GiB_(-62.4%25)-087DFF?style=flat-square)](#benchmarks-gb10-dedicated-single-gpu)
[![Talker P50](https://img.shields.io/badge/Talker_P50-31.7_ms_(RTF_0.396)-10B981?style=flat-square)](#benchmarks-gb10-dedicated-single-gpu)
[![License](https://img.shields.io/badge/License-Apache_2.0-087DFF?style=flat-square)](LICENSE)

[Quick Pull](#quick-pull-no-quantization-required) · [Why This Workflow](#why-this-workflow-is-needed) · [Repository Layout](#repository-layout) · [Quantize & Serve](#quantize-from-bf16--serve) · [DGX Spark Recipe](#dgx-spark-gb10--aarch64-recipe) · [Benchmarks](#benchmarks-gb10-dedicated-single-gpu) · [中文说明](#中文说明)

</div>

---

## Quick Pull (No Quantization Required)

Pull the pre-quantized, verified `8.85 GiB` NVFP4 checkpoint directly from Hugging Face:

```bash
hf download OctoNodeAI/LLaDA3.0-Live-NVFP4 --local-dir ./models/LLaDA3.0-Live-NVFP4
```

Official weights repository: **[`OctoNodeAI/LLaDA3.0-Live-NVFP4`](https://huggingface.co/OctoNodeAI/LLaDA3.0-Live-NVFP4)** (`thinker/` `6.61 GiB` + `talker/` `2.24 GiB` + `router/` + side-by-side WAV `samples/`).

---

## Why This Workflow Is Needed

1. **Memory bandwidth wall on unified-memory GPUs**: In original `LLaDA3.0-Live`, Talker reads `~5.0 GB` per `80 ms` audio frame and Thinker holds `15.91 GiB` of BF16 MoE experts (`26.32 GiB` total GPU allocation). Eager quantization frameworks without fused `W4A16` GEMV dequantize weights back to HBM before cuBLAS, making inference *slower* than BF16.
2. **Fused register-dequant Triton NVFP4 kernels (`nvfp4/triton_nvfp4.py`, `nvfp4/runtime.py`)**: Unpacks `FP4 E2M1` + block-16 `FP8 E4M3` + reciprocal `FP32` global scale directly in GPU registers — achieving **`37.5 μs`** vs `218.4 μs` FP32 (`5.8×` faster) and `152.2 μs` BF16 (`4.1×` faster) on a `6144 × 2048` `batch=1` projection on NVIDIA GB10.
3. **Strict mixed-precision protection zones**: Quantizes only the bandwidth-heavy linear layers (`8,832` routed MoE experts + `310` Talker/MTP layers, `0` underflow blocks) while preserving `Code2Wav` (**FP32**), `BiKDA` convolutions/gates & MoE `router` (**FP32**), and `audio_encoder` / `shared_experts` / `lm_head` (**BF16**) bit-identically.

---

## Repository Layout

| File | Purpose |
| --- | --- |
| [`nvfp4/triton_nvfp4.py`](nvfp4/triton_nvfp4.py) | Standard Blackwell NVFP4 packer + fused `W4A16` Triton GEMV kernel + micro-benchmark |
| [`nvfp4/runtime.py`](nvfp4/runtime.py) | Fused Thinker MoE & Talker NVFP4 runtime loaders (supports offline NVFP4 & online BF16 Talker) |
| [`scripts/quantize_thinker_nvfp4.py`](scripts/quantize_thinker_nvfp4.py) | Offline Thinker 23L × 128E MoE NVFP4 exporter (`15.91 → 6.61 GiB`) + numerical audit |
| [`scripts/quantize_talker_nvfp4.py`](scripts/quantize_talker_nvfp4.py) | Offline Talker 28L + 114 MTP NVFP4 exporter (`4.63 → 2.24 GiB`, `Code2Wav` strictly FP32) |
| [`scripts/smoke_test.py`](scripts/smoke_test.py) | End-to-end offline duplex + 24 kHz TTS smoke test & latency benchmark |
| [`scripts/bench_duplex_dynamics.py`](scripts/bench_duplex_dynamics.py) | Reproducible 14-scenario full-duplex dynamics benchmark (turn-taking, barge-in, backchannel, delegation) |
| [`scripts/serve_web_nvfp4.py`](scripts/serve_web_nvfp4.py) | Drop-in NVFP4 launcher for upstream `inclusionAI/LLaDA3.0-Live/hf/serve_web.py` |
| [`requirements.txt`](requirements.txt) · [`LICENSE`](LICENSE) · [`LEGAL.md`](LEGAL.md) | Python dependencies, Apache-2.0 license, and upstream legal notices |

---

## Runtime Compatibility Matrix

| Runtime | Status | Notes |
| --- | :---: | --- |
| **HF Native (`serve_web_nvfp4.py` & Python SDK)** | **✅ Ready Today** | Full-duplex browser WebSocket demo + offline Python API; works on `x86_64` and `aarch64` (DGX Spark). |
| **SGLang** | **🟡 Standard NVFP4 Format** | Standard Blackwell NVFP4 safetensors + `hf_quant_config.json` (`"global_scale_kind": "reciprocal"`). Upstream LLaDA3.0-Live SGLang images are currently `x86_64` BF16-only. |
| **vLLM** | **⏳ Pending Upstream Arch** | Upstream vLLM does not yet include `LLaDA3LiveForConditionalGeneration` (`BiKDA` + 400ms duplex state machine). |

---

## Quantize from BF16 & Serve

```bash
# 1. Clone upstream HF repo & this repo
git clone https://github.com/inclusionAI/LLaDA3.0-Live.git
git clone https://github.com/OctoNodeAI/llada3-live-nvfp4.git
cd llada3-live-nvfp4

# 2. Download original BF16 weights (skip if pulling OctoNodeAI/LLaDA3.0-Live-NVFP4 directly)
hf download inclusionAI/LLaDA3.0-Live --local-dir ./models/LLaDA3.0-Live

# 3. Export Thinker & Talker offline NVFP4 checkpoints
python scripts/quantize_thinker_nvfp4.py \
  --src ./models/LLaDA3.0-Live/thinker \
  --dst ./models/LLaDA3.0-Live-NVFP4/thinker

python scripts/quantize_talker_nvfp4.py \
  --src ./models/LLaDA3.0-Live/talker \
  --dst ./models/LLaDA3.0-Live-NVFP4/talker

cp -r ./models/LLaDA3.0-Live/router ./models/LLaDA3.0-Live-NVFP4/router

# 4. Run end-to-end smoke test
python scripts/smoke_test.py \
  --model-dir ./models/LLaDA3.0-Live-NVFP4 \
  --repo-hf ../LLaDA3.0-Live/hf \
  --mode ar

# 5. Launch official full-duplex browser demo
python scripts/serve_web_nvfp4.py \
  --model-root ./models/LLaDA3.0-Live-NVFP4 \
  --repo-hf ../LLaDA3.0-Live/hf \
  --mode ar \
  --port 18884
```

---

## DGX Spark (`GB10 / aarch64`) Recipe

```bash
# 1. Create Python 3.12 venv with CUDA 13.x aarch64 PyTorch + Triton
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch triton --index-url https://download.pytorch.org/whl/cu130
uv pip install -r requirements.txt

# 2. Persist Triton JIT cache to avoid recompilation on restart
export TRITON_CACHE_DIR="$HOME/.cache/triton_llada3_nvfp4"
export CUDA_VISIBLE_DEVICES=0

# 3. Verify fused Triton NVFP4 micro-benchmark (expected ~37.5 us on GB10)
python nvfp4/triton_nvfp4.py

# 4. Launch official full-duplex web demo in AR mode
python scripts/serve_web_nvfp4.py \
  --model-root ./models/LLaDA3.0-Live-NVFP4 \
  --repo-hf ../LLaDA3.0-Live/hf \
  --mode ar \
  --port 18884
```

> **Why `--mode ar`?** On `batch=1` memory-bandwidth-bound GPUs, `ar` (`tokens=1`) executes the single-token direct Triton MoE kernel (`8` active experts) and is significantly faster than `self_spec` (`tokens=8`).

---

## Benchmarks (GB10, Dedicated Single-GPU)

Measured on a clean idle **NVIDIA DGX Spark / GB10** (`sm_121a`, `aarch64`, 128 GB unified LPDDR5x, `273 GB/s`, `0` competing GPU processes, `torch 2.16.0+cu132`, `triton 3.9.0`, `transformers 5.2.0`, identical 16 kHz input WAVs, `seed=43`, `mode=ar`, `sampling=greedy`):

| Metric | Original BF16 (`inclusionAI/LLaDA3.0-Live`) | **Offline NVFP4 (`W4A16`)** | Improvement |
| --- | ---: | ---: | ---: |
| **Total Checkpoint Size** | `20.58 GiB` | **`8.85 GiB`** (`6.61` + `2.24`, `0` underflow) | **-57.0%** (`-11.73 GiB`) |
| **Steady GPU Allocation** | `26.32 GiB` (`15.91` + `10.41`) | **`9.91 GiB`** (`6.63` + `3.28`) | **-62.4%** (`-16.41 GiB`) |
| **Peak GPU Allocation** | `26.75 GiB` | **`14.47 GiB`** | **-45.9%** (`-12.28 GiB`) |
| **Cold Load Time** | `109.83 s` | **`45.37 s`** | **`2.42×` faster** |
| **Thinker 400ms Step (`ar`, 52 steps)** | Mean `101.5 ms` · `P50 79.3 ms` · `P95 164.7 ms` (`RTF 0.254`) | **Mean `87.1 ms` · `P50 64.2 ms` · `P95 139.4 ms` (`RTF 0.218`) · `0` late** | **`1.24×` faster (`P50`)** |
| **Talker 80ms Frame (`231` frames / `18.48s`)** | `P50 51.8 ms` · `P95 54.7 ms` · `RTF 0.649` | **`P50 31.7 ms` · `P95 34.8 ms` · Steady `RTF 0.396`** | **`1.63×` faster (`P50`)** |
| **Duplex Protocol Errors** | `0` | **`0`** | **Lossless** |
| **18.48s Bilingual ASR Round-Trip** | `231` frames · baseline | **`231` frames · 100% character- & punctuation-identical (`Qwen3-ASR-0.6B`)** | **Lossless** |

### Reproducible Full-Duplex Dynamics Mini-Suite (14 Bilingual Scenarios)

Reproducible via [`scripts/bench_duplex_dynamics.py`](scripts/bench_duplex_dynamics.py) (`4` turn-taking, `4` mid-speech barge-in interruptions, `2` soft backchannels, `4` ZH/EN task delegations):

| Full-Duplex Metric | Original BF16 | **Offline NVFP4** | Notes |
| --- | ---: | ---: | --- |
| **Turn-Taking Success / Mean Latency** | `4/4` · `158.8 ms` | **`4/4` · `129.0 ms`** | **`18.8%` faster** |
| **Barge-In Stop Rate / `P50` Latency** | `4/4` · `479.1 ms` | **`4/4` · `463.1 ms`** | 3/4 stopped in `462–466 ms` (`mean 963.8 ms`) |
| **Post-Interruption Reply `P50` Latency** | `158.7 ms` | **`133.7 ms`** | 3/4 replied in `133–135 ms` (`mean 233.9 ms`) |
| **Backchannel No-Cut Rate** | `2/2` | `1/2` | EN continued; ZH yielded gracefully |
| **Task Delegation Trigger Rate** | `4/4` | **`4/4`** | `100%` ZH + EN `<delegation>` trigger |
| **Total Protocol Errors** | `0` | **`0`** | Zero errors across all 14 scenarios |

---

## License

Apache-2.0. Built on [`inclusionAI/LLaDA3.0-Live`](https://github.com/inclusionAI/LLaDA3.0-Live) (Ant Group / inclusionAI, Apache-2.0). See [`LEGAL.md`](LEGAL.md) for upstream legal notices.

---

## 中文说明

本仓库提供面向 [`inclusionAI/LLaDA3.0-Live`](https://huggingface.co/inclusionAI/LLaDA3.0-Live) 的 **Blackwell 标准 NVFP4 (`W4A16`) 混合精度离线量化脚本、融合 Triton 内核与通用运行配方**，支持 **NVIDIA DGX Spark（`GB10 / SM121 / aarch64`）** 及任意标准 `x86_64` CUDA 显卡。

- **预量化权重（直接拉取免量化）**：[`OctoNodeAI/LLaDA3.0-Live-NVFP4`](https://huggingface.co/OctoNodeAI/LLaDA3.0-Live-NVFP4)（整套 `8.85 GiB`，常驻 GPU `9.91 GiB`）

### 快速复现 / 一键启动

```bash
# 直接拉取已量化权重
hf download OctoNodeAI/LLaDA3.0-Live-NVFP4 --local-dir ./models/LLaDA3.0-Live-NVFP4

# 离线冒烟与 14 场景全双工动态对比
python scripts/smoke_test.py --model-dir ./models/LLaDA3.0-Live-NVFP4 --repo-hf ../LLaDA3.0-Live/hf --mode ar

# 启动官方全双工浏览器 Demo
python scripts/serve_web_nvfp4.py --model-root ./models/LLaDA3.0-Live-NVFP4 --repo-hf ../LLaDA3.0-Live/hf --mode ar --port 18884
```

---

<div align="center">

Maintained by **[OctoNodeAI](https://huggingface.co/OctoNodeAI)** — Blackwell NVFP4 Quantization, Fused Triton Kernels & Reproducible DGX Spark Recipes

</div>
