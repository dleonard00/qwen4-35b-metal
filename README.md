# qwen4-35b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Alibaba Qwen4-35B-A3B](https://huggingface.co/alibaba/Qwen4-35B-A3B)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It serves the model's untouched native full 16-bit precision (`BF16`) weights (105 GB) with its built-in multi-token predictor — delivering over **9,400 tokens/s** prompt reading, **777 tokens/s** verbatim code editing, and up to **1,234 tokens/s** across 64 simultaneous users with zero quantization loss.

## Performance at a Glance

![Qwen4-35B-A3B Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory), comparing our previous 32-slot engine baseline against the latest 64-slot release:

| Benchmark | Previous Engine (32 Slots) | `qwen4-35b-metal` (64 Slots) | Improvement |
| :--- | ---: | ---: | :--- |
| **Single-User Speed (6-prompt median)** | 142.3 tokens/s | **142.4 tokens/s** (159.0 peak) | **100% bit-exact** (6/6 checksum match) |
| **Single-User Creative (temperature 0.6)** | 135.2 tokens/s | **138.0 tokens/s** (167.2 peak) | **+2.1% faster**, exact speculative sampling |
| **Thinking Mode (deterministic)** | 158.8 tokens/s | **158.7 tokens/s** (175.9 peak) | Full streaming reasoning & thinking blocks |
| **Code & File Editing (prompt-lookup)** | 755.1 tokens/s | **777.2 tokens/s** | **+2.9% faster**, 100% bit-exact output |
| **32 Simultaneous Users (deterministic)** | 1,003.0 tokens/s combined | **1,018.2 tokens/s** (939.0 end-to-end) | **+1.5% faster**, 32/32 exact match |
| **64 Simultaneous Users (deterministic)** | 1,003.0 *(capped at 32 slots)* | **1,196.5 tokens/s** (1,106.7 end-to-end) | **+19.3% higher peak**, 64/64 exact match |
| **64 Simultaneous Users (temperature 0.6)** | 762.9 *(capped at 32 slots)* | **1,234.2 tokens/s** (1,123.1 end-to-end) | **+61.8% higher creative peak** |
| **4K / 16K Cold Prompt Reading** | 8,922 / 8,455 tokens/s | **9,409 / 8,978 tokens/s** | **+5.5% / +6.2% faster** (9,502 / 9,091 GPU) |
| **4K / 16K Repeat Prompt Latency** | 49.3 / 50.8 ms | **1.34 ms / 2.66 ms** exact (**50.5 / 51.9 ms** tail-edit) | **36.8× / 19.1× faster** (**728×** vs cold 16K) |
| **Cold Start / Peak Memory / Swap** | 4.28 s / 108.8 GB | **4.88 s / 111.2 GB / 0 MB swap** | **2× user capacity**, flat 105.3 GB idle memory |

## Quality & Accuracy (gBench)

Evaluated live over HTTP with Google DeepMind's [`gBench`](https://github.com/google-deepmind/gbench) suite (Dec 2026):

- **Tier 1 Golden Set:** **PASS 14/14** (100%)
- **Tier 2 Evals (`--eval-limit 10`, 8/8 text suites):** **65.3%** raw overall | **65.3%** nuanced adjusted (+0.0)
- **Standout Suites:** `seal_tools` **95.2%**, `gsm8k` **90.0%**, `medxpertqa` **80.0%**, `mmlu_redux` **80.0%**
- **API & Tool Calling:** Verified structured OpenAI `tool_calls` (streaming & non-streaming) and `role: "tool"` / chat-template round-trip handling.

## What This Engine Accomplishes

- **Untouched Full 16-Bit Precision:** Runs the full 105 GB native `BF16` weights (35B total / 2.52B active parameters across 30 linear-attention and 10 full-attention Mixture-of-Experts layers, multi-stream residual connections, per-layer word-sequence embeddings, and 1-layer full-attention multi-token predictor) with zero quantization error.
- **Bit-Exact Scaling Up to 64 Simultaneous Users:** Doubles maximum concurrency from 32 to 64 users inside the same **5.5 GB** lazy virtual conversation memory pool, delivering **64/64** cryptographically identical greedy outputs compared to single-user generation.
- **Ultra-Fast Long-Document Reading & Instant Caching:** Reads cold 4K prompts at **9,409 tokens/s** and cold 16K prompts at **8,978 tokens/s** (passing 3/3 cold 16K needle-in-a-haystack checks), while repeated prompts hit the exact cache in **1.34–2.66 ms**.
- **Drop-In OpenAI & Anthropic APIs:** Serves OpenAI `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages` (streaming and non-streaming) with full thinking/reasoning block support and zero full-Xcode requirement.

## How We Achieved These Improvements

- **High-Occupancy Tiled Flash Attention & Direct-Gather Mixture-of-Experts:** Redesigned the full-attention prefill kernel to alias its temporary score and probability buffers into an exact 16 KB on-chip memory footprint, doubling active GPU workgroups per core and cutting 16K attention time by **24.9%**. Paired with register-cached direct-gather Mixture-of-Experts kernels and a 256-workgroup parallel linear-attention recurrence pass, this pushes 4K and 16K prompt reading past **9,400** and **8,970 tokens/s**.
- **Elastic 64-Slot Virtual Conversation Memory Pool:** Packs up to 64 concurrent users (at 4K each, or dynamically larger contiguous spans for 8K, 16K, and 32K contexts) inside a single 5.5 GB lazily faulted memory pool — keeping idle memory completely flat at **105.3 GB** with zero swap usage.
- **Hardware Matrix-Accelerated Creative Batching & Vectorized Sampling:** Enabled lossless Apple M5 matrix acceleration across dense and residual layers during large creative-sampling batches (`temperature > 0`), paired with stack-allocated distribution buffers and vectorized GPU softmax sampling — lifting 64-user creative throughput to **1,234 tokens/s**.
- **Escalating Prompt-Lookup Decoding for Code Edits:** Matches repeated spans directly from the input prompt and escalates verification depth up to 127 tokens per pass, achieving **777.2 tokens/s** on verbatim file-editing workloads with verified bit-exact output.
- **4-Worker Tokenizer Pool & Zero-Overhead Exact-Repeat Caching:** Runs 4 parallel prompt-tokenizer workers (routing long prompts stickily to a dedicated cached worker for fast repeat tokenization) and captures full-prompt snapshots asynchronously after the first token is sent, cutting repeat 4K and 16K time to first token from ~50 ms down to **1.34 ms** and **2.66 ms**.

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Starts with hardware roofline calculations on Apple M5 Ultra (comparing actual speed against the chip's theoretical compute and 990.7 GB/s unified memory-bandwidth ceilings), enforces strict output-parity checksums, and validates every optimization with controlled A/B measurements.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges local bottlenecks once incremental tweaks plateau, unlocking structural leaps such as the exact-16 KB union-aliased Flash Attention kernel, the elastic 64-slot virtual conversation memory pool, and post-first-token zero-cost exact-repeat snapshots.

Every improvement was kept only if it delivered a measurable live HTTP speedup while passing full output-equivalence checks and long-context needle-in-a-haystack recall tests.

## Getting Started

### Hardware & Software Requirements

- **Mac:** Single **Apple M5 Ultra Mac Studio (512 GB unified memory)** with stock macOS memory settings.
- **Software:** macOS 26.2 or newer, Xcode Command Line Tools (`clang++` with C++20 support; full Xcode is optional because Metal 4.1 shaders compile automatically at runtime), and [`uv`](https://docs.astral.sh/uv/) for isolated Python dependencies.

### Download Weights

```bash
hf download alibaba/Qwen4-35B-A3B \
  --local-dir "$HOME/models/alibaba/Qwen4-35B-A3B"
```

### Build & Run

```bash
# 1. Set up the isolated Python environment (prompt tokenizer helper)
uv sync

# 2. Build the native C++20 binaries (compiles Metal 4.1 shaders at runtime without full Xcode)
make binaries -j4

# 3. Start the native C++20 HTTP server on port 8127
QWEN4_PORT=8127 ./start.sh start

# Check status or stop cleanly
QWEN4_PORT=8127 ./start.sh status
QWEN4_PORT=8127 ./start.sh stop
```

### Quick API Test

```bash
# OpenAI Chat Completions API
curl -s http://127.0.0.1:8127/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# Anthropic Messages API
curl -s http://127.0.0.1:8127/v1/messages \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "max_tokens": 128,
    "temperature": 0.0,
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}]
  }'
```

## Credits & Acknowledgements

- **Alibaba Qwen Team** — for releasing [`alibaba/Qwen4-35B-A3B`](https://huggingface.co/alibaba/Qwen4-35B-A3B) with its hybrid linear/full-attention Mixture-of-Experts architecture, multi-stream residual connections, per-layer embeddings, and built-in multi-token predictor.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for mathematically lossless speculative rejection and residual sampling.
- **Apoorv Saxena (`@apoorvumang`)** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for prompt-suffix drafting extended here with escalating verification.
- **Tri Dao** — [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) for online-softmax tiled attention and split-memory decoding algorithms.
- **Songlin Yang & Yu Zhang** — [*Gated Delta Networks*](https://arxiv.org/abs/2412.06464) and [*Flash Linear Attention*](https://github.com/fla-org/flash-linear-attention) for chunked parallel linear-attention recurrence algorithms.
- **Ultima Forge (`@VTX_727`)** — [X benchmark discussion](https://x.com/VTX_727/status/2129959061118468563) motivating roofline-driven grouped Mixture-of-Experts prefill and Apple M5 matrix-tiling optimizations.
- **Evaluation & Agentic Optimization Playbooks:** Google DeepMind [`gBench`](https://github.com/google-deepmind/gbench) for Golden Set and Tier 2 evaluation; [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
