# qwengine

A C++20 / CUDA inference engine for **Qwen4-35B-A3B (NVFP4)** on a single **NVIDIA Blackwell GPU** (`sm_120a`, >= 32 GB VRAM — RTX 5090 / RTX PRO 6000).

[NVFP4 Model (HF)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated) · [Imatrix GGUFs (HF)](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF) · [Quick Install](#quick-install) · [Benchmarks](#benchmarks-rtx-5090) · [Toggling `--loop`](#toggling-recurrent-depth-looping---loop)

---

## Highlights

- **Fast cold start:** Loads Hugging Face safetensors directly in ~4 s with zero offline conversion.
- **Native DFlash2 speculative decoding:** Up to **1,145–1,449 tok/s** on RTX 5090 (built-in MTP fallback when omitted).
- **Full 256K context in 32 GB VRAM:** `23.85 GiB` VRAM at `--ctx 262144` with DFlash2; automatically places the 19.1 GiB FP8 PLE table in VRAM on 48–96+ GB GPUs (parallel `mmap` + page-cache pre-warming on 32 GB GPUs).
- **Native recurrent-depth looping (`--loop`):** CUDA-graphed `T=2/3` Open-Channel v4 loop bridges (`22.8 MiB`) with DFlash2, prefix-cache reuse, and full 256K ctx in `25.4–26.5 GiB` VRAM — off by default and toggleable anytime.
- **Ships with v3 Ultra-Low Refusal NVFP4:** `0.9%` actual refusals (`3/340`), `0.0131` held-out KLD (`97.4%` top-1 agreement vs base), `41/60` LiveCodeBench v6, `53/60` AIME 24+25, `44/44` Math/Code/MCQ, and `7/7` OpenAI tool-calling tests.
- **OpenAI-compatible server (`qwengine-serve`):** `/v1/chat/completions`, `/v1/models`, `/health`, SSE streaming, `reasoning_effort` (`xhigh`/`high`/`low`/`off`), tool calling, and multi-turn prefix caching.

---

## Quick Install

No system CUDA toolkit or Python setup required (Linux x86_64, Blackwell GPU >= 32 GB VRAM, NVIDIA driver >= 580, >= 32 GB RAM / 64 GB recommended on 32 GB GPUs):

```bash
curl -fsSL https://raw.githubusercontent.com/satellitedown/qwengine/main/get.sh | bash
```

Choose **1** to build `qwengine` and download the pinned model (`46.1 GB`), and **5** to install the `qwengine` CLI:

```bash
qwengine start    # start background server on http://127.0.0.1:8004/v1 (256K ctx)
qwengine status   # /health, /v1/models, and GPU memory
qwengine logs -f  # follow server logs
qwengine stop     # stop server and release VRAM
qwengine update   # pull updates, rebuild, and delta-upgrade only changed model shards
```

---

## Toggling Recurrent-Depth Looping (`--loop`)

Looping is **off by default (`T=1`)** and can be toggled on or off anytime with any Open-Channel v4 `mlx`/`sushi` loop adapter (such as [`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B)).

### Server (`qwengine` CLI)

```bash
# Enable T=3 looping (or T=2 for less speed overhead)
QWENGINE_LOOP_DIR=/path/to/loop-adapter QWENGINE_LOOP_DEPTH=3 qwengine restart

# Disable looping (return to standard T=1)
unset QWENGINE_LOOP_DIR QWENGINE_LOOP_DEPTH && qwengine restart
```

To persist looping across restarts, set `QWENGINE_LOOP_DIR` and `QWENGINE_LOOP_DEPTH=3` (and optionally `QWENGINE_LOOP_CD_OMEGA=0.15`) in `~/.config/qwengine/env`. Remove or set `QWENGINE_LOOP_DEPTH=1` to disable.

### Direct CLI / Server Flags

```bash
# Enable (--loop-depth 2 or 3)
./build/apps/qwengine --model-dir /path/to/qwen4-nvfp4 --dflash-dir /path/to/dflash2 \
  --loop /path/to/loop-adapter --loop-depth 3 --prompt "Solve ..."

# Disable (omit --loop or pass --loop-depth 1)
./build/apps/qwengine --model-dir /path/to/qwen4-nvfp4 --dflash-dir /path/to/dflash2 \
  --prompt "Solve ..."
```

| Depth | Adapter VRAM | 256K Ctx VRAM | `coding-turn1` (DFlash2) | Real Thinking Decode |
|---|---:|---:|---:|---:|
| `T=1` (off, default) | `0 MiB` | `23.85 GiB` | `718 tok/s` | `650–715 tok/s` |
| `T=2` | `22.5 MiB` | `25.39 GiB` | `672 tok/s` | `~530 tok/s` |
| `T=3` | `22.8 MiB` | `26.54 GiB` | `558 tok/s` | `410–450 tok/s` |

---

## Benchmarks (RTX 5090)

### Throughput (`--kv k8v8 --dense fp8 --prefill-chunk 4096`)

| Workload | No Spec | MTP (`auto`) | DFlash2 (`auto`) |
|---|---:|---:|---:|
| `coding-turn1` (greedy) | 396 tok/s | 766 tok/s | **1,145 tok/s** |
| `coding-turn2` (greedy) | 402 tok/s | 625 tok/s | **695 tok/s** |
| `coding-turn1` (sampled) | 330 tok/s | — | **882 tok/s** (peak 1,032) |
| `pp4096 + tg256` | 381 tok/s | 656 tok/s | **1,274 tok/s** (`13.6K` pp/s) |
| `pp32768 + tg256` | 365 tok/s | 1,346 tok/s | **1,449 tok/s** (`13.2K` pp/s) |

### Default Model (`satellitedown/Qwen4-35B-A3B-NVFP4-Abliterated` v3)

| Metric | Untouched Base | Abliterated v1 | **Abliterated v3 (Default)** |
|---|---:|---:|---:|
| **Actual Held-Out Refusals** (`340` prompts) | `83.8%` (`285`) | `10.0%` (`34`) | **`0.9%` (`3/340`)** (`2.1%` incl. 4 caps) |
| **Held-Out KLD vs Base** (answers / text) | `0.0000` / `0.0000` | `0.0289` / `0.0048` | **`0.0131` / `0.0033`** (`97.4%` top-1) |
| **LiveCodeBench v6** (`60` probs, greedy) | — | — | **`41/60` (`68.3%`, hard `14/27`)** |
| **AIME 2024 + 2025** (`60` probs, `seed=42`) | — | — | **`53/60` (`88.3%`)** |
| **Math / Code / MCQ Capability** | `44/44` | `44/44` | **`44/44` (`100%`)** |
| **OpenAI API Tool-Calling Suite** | — | — | **`7/7` PASS** (incl. parallel, SSE, 16.8K edit) |

Non-abliterated base weights ([`Integral-Inference/Qwen4-35B-A3B-NVFP4`](https://huggingface.co/Integral-Inference/Qwen4-35B-A3B-NVFP4)) also work out of the box via `--model-dir` or `QWENGINE_MODEL_DIR`. Companion imatrix GGUFs (`IQ4_XS`, `Q4_K_M`, `Q6_K`, `Q8_0`) are available at [`satellitedown/Qwen4-35B-A3B-Abliterated-GGUF`](https://huggingface.co/satellitedown/Qwen4-35B-A3B-Abliterated-GGUF).

---

## Manual Build & CLI Usage

```bash
# Build release binary
cmake --preset release -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j

# Run unit & GPU kernel tests
cmake --preset dev -DCMAKE_CUDA_COMPILER=/opt/cuda/bin/nvcc
cmake --build build -j && ctest --preset dev --output-on-failure

# Start server directly
./build/apps/qwengine-serve \
  --model-dir /path/to/qwen4-nvfp4 \
  --dflash-dir /path/to/qwen4-dflash2 \
  --host 127.0.0.1 --port 8004 --ctx 262144
```

---

## Credits & License

- **Base Model:** [Qwen](https://huggingface.co/Qwen) (`Qwen/Qwen4-35B-A3B`)
- **NVFP4 Quantization:** [Integral Inference](https://huggingface.co/Integral-Inference) (`Integral-Inference/Qwen4-35B-A3B-NVFP4`)
- **Loop Bridge Format & Phase-A Adapter:** Jason Titus ([`sliderforthewin/Looped-Qwen4-35B-A3B`](https://huggingface.co/sliderforthewin/Looped-Qwen4-35B-A3B), MIT License)
- **License:** Apache License 2.0 — see [LICENSE](LICENSE) and [NOTICE](NOTICE).
