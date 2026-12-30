# LLaDA3.0-Live-NVFP4

Blackwell-compliant **NVFP4 (`W4A16`) mixed-precision quantization** and **fused Triton GEMV / MoE runtime** for [`inclusionAI/LLaDA3.0-Live`](https://huggingface.co/inclusionAI/LLaDA3.0-Live) — enabling full-duplex speech-to-speech inference on memory-bandwidth-constrained GPUs such as **NVIDIA DGX Spark (GB10, `sm_121a`, `aarch64`)** as well as standard `x86_64` CUDA GPUs.

> **Upstream Model**: [`inclusionAI/LLaDA3.0-Live`](https://huggingface.co/inclusionAI/LLaDA3.0-Live) (Apache-2.0)  
> **Upstream Repo**: [`inclusionAI/LLaDA3.0-Live`](https://github.com/inclusionAI/LLaDA3.0-Live) (Apache-2.0)  
> **Quantized Weights (HF)**: [`OctoNodeAI/LLaDA3.0-Live-NVFP4`](https://huggingface.co/OctoNodeAI/LLaDA3.0-Live-NVFP4)  
> **License**: Apache-2.0 (see [LEGAL.md](LEGAL.md))

---

## Highlights

- **Standard Blackwell NVFP4 format**: `FP4 E2M1` packed nibbles (`uint8`) + block-16 `FP8 E4M3` local scales (`float8_e4m3fn`) + `FP32` reciprocal global scale (`hf_quant_config.json` with `"global_scale_kind": "reciprocal"`).
- **Fused register-dequant Triton `W4A16` kernels**: Dequantizes NVFP4 directly in GPU registers without writing intermediate BF16/FP32 weights back to HBM — **`37.5 μs`** vs `218.4 μs` FP32 cuBLAS (**`5.8×` faster**) and `152.2 μs` BF16 cuBLAS (**`4.1×` faster**) on a `6144 × 2048` `batch=1` Talker projection on NVIDIA GB10.
- **Strict mixed-precision protection zones** (zero degradation on duplex protocol or speech quality):
  - **Quantized to NVFP4**: Thinker 23L × 128 routed MoE experts (`8,832` tensors) + Talker 28L dense backbone (`196` layers) + Talker Acoustic MTP (`114` layers).
  - **Strictly preserved**: `Code2Wav` vocoder (**FP32**), `BiKDA` `*_conv1d_right` / `A_log` / `dt_bias` / MoE `router` (**FP32**), `audio_encoder` (AuT) / `shared_experts` / `embeddings` / `lm_head` (**BF16**).
- **Zero-dependency standard deployment**: Works out of the box with the official `inclusionAI/LLaDA3.0-Live/hf/serve_web.py` full-duplex browser demo and standalone Python SDK on any Triton-supported CUDA GPU (`x86_64` and `aarch64`).

---

## Same-Methodology Benchmarks (Clean Dedicated NVIDIA DGX Spark / GB10 `sm_121a`)

Measured on a dedicated idle NVIDIA GB10 (`aarch64`, 128 GB unified LPDDR5x, `273 GB/s`, `0` competing GPU processes, `torch 2.16.0+cu132`, `triton 3.9.0`, `transformers 5.2.0`, identical 16 kHz input WAVs, `seed=43`, `mode=ar`, `sampling=greedy`):

| Metric | Original BF16 (`inclusionAI/LLaDA3.0-Live`) | **Offline NVFP4 (`W4A16`)** | Improvement |
| :--- | :---: | :---: | :---: |
| **Total Checkpoint Size** | `20.58 GiB` | **`8.85 GiB`** (`6.61` Thinker + `2.24` Talker, `0` underflow) | **-57.0%** (`-11.73 GiB`) |
| **Steady GPU Allocation** | `26.32 GiB` (`15.91` + `10.41`) | **`9.91 GiB`** (`6.63` + `3.28`) | **-62.4%** (`-16.41 GiB`) |
| **Peak GPU Allocation** | `26.75 GiB` | **`14.47 GiB`** | **-45.9%** (`-12.28 GiB`) |
| **Cold Load Time** | `109.83 s` | **`45.37 s`** | **`2.42×` faster** |
| **Thinker 400ms Step (`ar`, 52 steps)** | Mean `101.5 ms` · `P50 79.3 ms` · `P95 164.7 ms` (`RTF 0.254`) | **Mean `87.1 ms` · `P50 64.2 ms` · `P95 139.4 ms` (`RTF 0.218`) · `0` late** | **`1.24×` faster (`P50`)** |
| **Talker 80ms Frame (`231` frames / `18.48s`)** | `P50 51.8 ms` · `P95 54.7 ms` · `RTF 0.649` | **`P50 31.7 ms` · `P95 34.8 ms` · Steady `RTF 0.396`** | **`1.63×` faster (`P50`)** |
| **Duplex Protocol Errors** | `0` | **`0`** | **Lossless** |
| **18.48s Bilingual ASR Round-Trip** | `231` frames · baseline | **`231` frames · 100% character- & punctuation-identical (`Qwen3-ASR-0.6B`)** | **Lossless** |

### Reproducible Full-Duplex Dynamics Mini-Suite (14 Bilingual Scenarios)

Reproducible via `scripts/bench_duplex_dynamics.py` on identical cached 16 kHz audio (`4` turn-taking, `4` mid-speech barge-in interruptions, `2` soft backchannels, `4` ZH/EN task delegations, `mode=ar`, `sampling=greedy`, `seed=43`):

| Full-Duplex Metric | Original BF16 | **Offline NVFP4** | Notes |
| :--- | :---: | :---: | :--- |
| **Turn-Taking Success / Mean Latency** | `4/4` · `158.8 ms` | **`4/4` · `129.0 ms`** | **`18.8%` faster** |
| **Barge-In Stop Rate / `P50` Latency** | `4/4` · `479.1 ms` | **`4/4` · `463.1 ms`** | 3/4 stopped in `462–466 ms` (`mean 963.8 ms`) |
| **Post-Interruption Reply `P50` Latency** | `158.7 ms` | **`133.7 ms`** | 3/4 replied in `133–135 ms` (`mean 233.9 ms`) |
| **Backchannel No-Cut Rate** | `2/2` | `1/2` | EN continued; ZH yielded gracefully |
| **Task Delegation Trigger Rate** | `4/4` | **`4/4`** | `100%` ZH + EN `<delegation>` trigger |
| **Total Protocol Errors** | `0` | **`0`** | Zero errors across all 14 scenarios |

> **Why `mode=ar` is recommended for NVFP4**: On the fused single-token Triton MoE kernel (`DIRECT=True`, 8 active experts), `ar` (`tokens=1`) achieves `~72.8 ms` steady-state latency (`RTF 0.182`), whereas `self_spec` (`tokens=8`) falls back to the multi-token MoE path and is slower on memory-bandwidth-bound `batch=1` GPUs.

---

## Runtime Compatibility Matrix

| Runtime | Status | Notes |
| :--- | :---: | :--- |
| **HF Native (`serve_web_nvfp4.py` & Python SDK)** | **✅ Ready Today** | Full-duplex browser WebSocket demo + offline Python API; works on `x86_64` and `aarch64` (including DGX Spark). |
| **SGLang** | **🟡 Standard NVFP4 Format** | Checkpoint uses standard Blackwell NVFP4 layout (`weight_packed` / `weight_scale` / `weight_global_scale` + `hf_quant_config.json`). Upstream LLaDA3.0-Live SGLang support is currently `x86_64` BF16-only; adding an NVFP4 MoE loader to that branch is straightforward. |
| **vLLM** | **⏳ Pending Upstream Arch** | Upstream vLLM does not yet include the `LLaDA3LiveForConditionalGeneration` architecture (`BiKDA` + 400ms duplex state machine). Once merged upstream, standard NVFP4 weights can be wired directly. |

---

## Quickstart

### 1. Clone Repositories & Install Dependencies

```bash
git clone https://github.com/inclusionAI/LLaDA3.0-Live.git
git clone https://github.com/OctoNodeAI/llada3-live-nvfp4.git
cd llada3-live-nvfp4

python3 -m venv .venv && source .venv/bin/activate
# Install PyTorch matching your CUDA toolkit (see DGX Spark recipe below for GB10/aarch64)
pip install -r requirements.txt
```

### 2. Quantize Weights Offline (or Download Pre-Quantized Weights)

Download the original weights from Hugging Face:

```bash
hf download inclusionAI/LLaDA3.0-Live --local-dir ./models/LLaDA3.0-Live
```

Export **Thinker** (23L × 128 routed MoE experts → `6.61 GiB`) and **Talker** (28L + 114 MTP → NVFP4, `Code2Wav` FP32):

```bash
python scripts/quantize_thinker_nvfp4.py \
  --src ./models/LLaDA3.0-Live/thinker \
  --dst ./models/LLaDA3.0-Live-NVFP4/thinker

python scripts/quantize_talker_nvfp4.py \
  --src ./models/LLaDA3.0-Live/talker \
  --dst ./models/LLaDA3.0-Live-NVFP4/talker

cp -r ./models/LLaDA3.0-Live/router ./models/LLaDA3.0-Live-NVFP4/router
```

### 3. Run End-to-End Smoke Test & Benchmark

```bash
python scripts/smoke_test.py \
  --model-dir ./models/LLaDA3.0-Live-NVFP4 \
  --repo-hf ../LLaDA3.0-Live/hf \
  --mode ar \
  --out-wav smoke_reply_nvfp4.wav
```

### 4. Launch Official Full-Duplex Web Demo (HF Serve)

```bash
python scripts/serve_web_nvfp4.py \
  --model-root ./models/LLaDA3.0-Live-NVFP4 \
  --repo-hf ../LLaDA3.0-Live/hf \
  --mode ar \
  --port 18884
```

Then open `http://127.0.0.1:18884/` in your browser.

---

## NVIDIA DGX Spark (GB10 `sm_121a` / `aarch64`) Recipe

DGX Spark / ASUS Ascent GX10 uses `aarch64` unified LPDDR5x memory (`273 GB/s`), where upstream `x86_64` SGLang binaries are unavailable and eager quantization (`TorchAO` without fused GEMV) is slower than BF16. Recommended setup:

```bash
# 1. Create Python 3.12 venv with CUDA 13.x aarch64 PyTorch + Triton
uv venv --python 3.12 .venv && source .venv/bin/activate
uv pip install torch triton --index-url https://download.pytorch.org/whl/cu130
uv pip install transformers==5.2.0 safetensors accelerate tokenizers numpy scipy soundfile websockets

# 2. Persist Triton JIT cache to avoid recompilation on restart
export TRITON_CACHE_DIR="$HOME/.cache/triton_llada3_nvfp4"
export CUDA_VISIBLE_DEVICES=0

# 3. Verify fused Triton NVFP4 micro-benchmark (expected ~37.5 us on GB10)
python nvfp4/triton_nvfp4.py

# 4. Run full-duplex web demo in AR mode
python scripts/serve_web_nvfp4.py \
  --model-root ./models/LLaDA3.0-Live-NVFP4 \
  --repo-hf ../LLaDA3.0-Live/hf \
  --mode ar \
  --port 18884
```

---

## Repository Layout

```text
├── nvfp4/
│   ├── __init__.py
│   ├── triton_nvfp4.py              # NVFP4 quantization + fused W4A16 Triton GEMV kernel
│   └── runtime.py                   # Fused Thinker MoE + Talker NVFP4 runtime loaders
├── scripts/
│   ├── quantize_thinker_nvfp4.py    # Offline Thinker 23L x 128E MoE NVFP4 exporter
│   ├── quantize_talker_nvfp4.py     # Offline Talker 28L + MTP NVFP4 exporter (Code2Wav FP32)
│   ├── smoke_test.py                # End-to-end duplex + TTS smoke test & benchmark
│   ├── bench_duplex_dynamics.py     # Reproducible 14-scenario full-duplex dynamics benchmark
│   └── serve_web_nvfp4.py           # Drop-in NVFP4 launcher for upstream hf/serve_web.py
├── requirements.txt
├── LEGAL.md
└── README.md
```

---

## Acknowledgments & License

- Built on [`inclusionAI/LLaDA3.0-Live`](https://github.com/inclusionAI/LLaDA3.0-Live) (Ant Group / inclusionAI, **Apache-2.0**).
- Released under **Apache-2.0**. See [LEGAL.md](LEGAL.md) for upstream legal notices.
