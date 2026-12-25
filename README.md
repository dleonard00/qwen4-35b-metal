# qwen4-35b-metal

[![License: MITNC-1.0](https://img.shields.io/badge/License-MITNC--1.0-red.svg)](LICENSE)

A bare-metal C++20 and Apple Metal 4.1 inference engine and local HTTP server for **[Alibaba Qwen4-35B-A3B](https://huggingface.co/alibaba/Qwen4-35B-A3B)**, specifically optimized for a **single Apple M5 Ultra Mac Studio (512 GB unified memory)**. It serves the model's untouched native full 16-bit precision (`BF16`) weights (105 GB) across its full native **1,048,576-token (1M) context window** with **3D interleaved M-RoPE multi-image vision**, its built-in multi-token predictor, full `reasoning_effort` controls (`off`/`low`/`high`/`xhigh`), and up to **1,234 tokens/s** across 64 simultaneous users with zero quantization loss.

## Performance at a Glance

![Qwen4-35B-A3B Performance Comparison](docs/performance.svg)

All numbers below were measured live over HTTP on a single Apple M5 Ultra Mac Studio (512 GB unified memory), covering both our 64-slot throughput release and our latest 1M-context + M-RoPE vision upgrade:

| Benchmark | Previous 32K Baseline | `qwen4-35b-metal` (1M + Vision) | Result |
| :--- | ---: | ---: | :--- |
| **Single-User Decode (c1, deterministic)** | 144.6 tokens/s | **144.2 tokens/s** (148.0 peak) | **99.7% retention** (+0 ms boot, +0 GB text RSS) |
| **Concurrent Decode (c4 / c8 / c16 / c64)** | 307.6 / 436.4 / 587.8 / 989.2 | **315.0 / 464.0 / 603.4 / 989.4 tokens/s** | **100.0–106.3%** (up to **1,234 tokens/s** creative) |
| **Code & File Editing (prompt-lookup)** | 755.1 tokens/s | **777.2 tokens/s** | **+2.9% faster**, 100% bit-exact output |
| **16K Cold Prompt Reading** | 8,996.7 tokens/s | **8,905.7 tokens/s** (1.97 s) | **99.0% retention** (1.34–2.66 ms exact repeat) |
| **Long-Context Needle Recall (4K → 1M)** | Capped at 32K | **6/6 PASS up to 1,024,637 tokens** | **32× context**, **0.00 MB swap** per rung |
| **Memory Footprint (Cold / Active Peak)** | 105.3 GB RSS (135 GB phys) | **105.3 GB RSS** (**168–172 GB** peak phys) | Flat idle RSS, **0.00 MB swap** across 1M |

### Long-Context Needle-in-a-Haystack Ladder (Verified Live)

| Prompt Length | Time to First Token | Prompt Reading | Decode Speed | SSE Keepalives | Needle Recall | Swap Delta |
| ---: | ---: | ---: | ---: | ---: | :---: | ---: |
| **4,230 tokens** | 0.51 s | 8,303 tokens/s | 87.3 tokens/s | 0 | **PASS** | 0.00 MB |
| **17,535 tokens** | 1.97 s | 8,906 tokens/s | 85.6 tokens/s | 0 | **PASS** | 0.00 MB |
| **70,172 tokens** | 10.97 s | 6,399 tokens/s | 53.2 tokens/s | 2 | **PASS** | 0.00 MB |
| **287,493 tokens** | 115.3 s (1.9 min) | 2,493 tokens/s | 17.1 tokens/s | 22 | **PASS** | 0.00 MB |
| **575,046 tokens** | 431.4 s (7.2 min) | 1,333 tokens/s | 9.6 tokens/s | 86 | **PASS** | 0.00 MB |
| **1,024,637 tokens** | 1,226.3 s (20.4 min) | 836 tokens/s | 5.7 tokens/s | 244 | **PASS** | 0.00 MB |

## Quality, Vision & API Parity

- **gBench Evaluation (Google DeepMind [`gBench`](https://github.com/google-deepmind/gbench)):** **PASS 14/14** (100%) Tier 1 Golden Set; **65.3%** Tier 2 overall (`seal_tools` **95.2%**, `gsm8k` **90.0%**, `medxpertqa` **80.0%**, `mmlu_redux` **80.0%**).
- **Qwen4 3D M-RoPE Multi-Image Vision (`mm_sidecar/`):** Verified single-image, high-resolution real photographs (up to 16K vision tokens), 10-image multi-image batches in a single request, and Anthropic `/v1/messages` base64 images. Text-only requests bypass the sidecar completely (**0 ms** startup impact, **0 GB** cold RSS overhead, and zero changes to the Metal decode loop).
- **Reasoning Effort, Tools & Guardrails:** Verified all four `reasoning_effort` levels (`off`, `low`, `high`, `xhigh`) with clean reasoning-length scaling, structured OpenAI `tool_calls` (streaming & non-streaming), Anthropic `/v1/messages`, 5-second SSE keepalives during long prefills, 256 MiB request body cap, `max_tokens` clamping, and HTTP 400 prompt-overflow protection.

## What This Engine Accomplishes

- **Untouched Full 16-Bit Precision at Native 1M Context:** Runs the full 105 GB native `BF16` weights (35B total / 2.52B active parameters across 30 linear-attention and 10 full-attention Mixture-of-Experts layers, multi-stream residual connections, per-layer word-sequence embeddings, and 1-layer full-attention multi-token predictor) up to **1,048,576 tokens** with zero quantization loss.
- **Zero-Drift 1M Positional Precision & Adaptive Chunking:** Replaces standard 32-bit rotary phase arithmetic with exact 64-bit Q0.64 phase reduction (`< 3e-7` sin/cos error at 1M positions), paired with adaptive prefill chunking (`6144` under 64K, `2048` up to 256K, `1024` past 256K) to prevent macOS GPU watchdog timeouts without touching short-context throughput.
- **Lazy Multimodal Sidecar with Native 3D M-RoPE:** Loads only the Qwen4 vision tower on demand in an isolated persistent MLX sidecar (`mm_sidecar/`, ~1.3 GB typical footprint), streams BF16 visual embeddings over shared memory, scatters them across all four residual streams, and applies interleaved 3D M-RoPE (`[11, 11, 10]`) during full-attention prefill plus exact `mrope_delta` offsets during decode.
- **Elastic 64-Slot Virtual Conversation Memory Pool:** Packs up to 64 simultaneous users (or dynamically wider contiguous spans up to 1 × 1M, 2 × 512K, 4 × 256K, 8 × 128K, or 16 × 64K) inside a single 22 GB lazily faulted memory pool — keeping cold RSS flat at **105.3 GB** (168–172 GB active physical footprint) with **0.00 MB** swap.
- **Drop-In OpenAI & Anthropic APIs:** Serves OpenAI `/v1/chat/completions`, `/v1/completions`, and Anthropic `/v1/messages` (streaming and non-streaming) with zero full-Xcode requirement.

## How We Achieved These Improvements

- **High-Occupancy Tiled Flash Attention & Direct-Gather Mixture-of-Experts:** Aliases temporary attention score and probability buffers into an exact 16 KB on-chip memory footprint, doubling active GPU workgroups per core and pushing cold 16K prompt reading to **8.9K–9.0K tokens/s** alongside register-cached direct-gather Mixture-of-Experts and parallel linear-attention recurrence kernels.
- **Exact 64-Bit RoPE & Interleaved 3D M-RoPE:** Uses precomputed Q0.64 phase increments for `theta = 10,000,000` (`rotary_dim = 64`) wrapped into signed `[-pi, +pi]` before `metal::precise::cos/sin`, eliminating 32-bit phase drift across 1M tokens while supporting exact 3D `(T, H, W)` interleaved rotary coordinates for image and video inputs.
- **Hardware Matrix-Accelerated Creative Batching & Escalating Prompt-Lookup Decoding:** Combines Apple M5 matrix acceleration for large creative batches (up to **1,234 tokens/s** at 64 users) with escalating suffix-matching verification for verbatim code editing (**777.2 tokens/s**), a 4-worker bounded-LRU tokenizer pool, and instant exact-repeat prefix snapshots (capped at 128K per slot to keep memory bounded).

## Development Methodology

This engine was built and tuned using AI coding-agent **skills** — reusable Markdown playbooks that guide an AI coding assistant through a disciplined engineering workflow:

- **[Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill):** Starts with hardware roofline calculations on Apple M5 Ultra (comparing actual speed against the chip's theoretical compute and 990.7 GB/s unified memory-bandwidth ceilings), enforces strict output-parity checksums, and validates every optimization with controlled A/B measurements.
- **[Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37)** *(inspired by [Attention Heads](https://www.attentionheads.ai/move-37))*: Challenges local bottlenecks once incremental tweaks plateau, unlocking structural leaps such as the exact-16 KB union-aliased Flash Attention kernel, the elastic 64-slot 1M virtual conversation memory pool, and the zero-overhead lazy vision sidecar architecture.

Every improvement was kept only if it preserved short-context speed (`>= 95%` baseline retention) while passing full output-equivalence, vision, tool-calling, and 1M needle-in-a-haystack recall checks.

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

# 2. (Optional) Set up the isolated vision sidecar environment for image/video inputs
(cd mm_sidecar && uv sync)

# 3. Build the native C++20 binaries (compiles Metal 4.1 shaders at runtime without full Xcode)
make binaries -j4

# 4. Start the native C++20 HTTP server on port 8127 (default MAX_CTX=1048576)
QWEN4_PORT=8127 ./start.sh start

# Check status or stop cleanly
QWEN4_PORT=8127 ./start.sh status
QWEN4_PORT=8127 ./start.sh stop
```

### Quick API Tests

```bash
# OpenAI Chat Completions with reasoning_effort ("off" | "low" | "high" | "xhigh")
curl -s http://127.0.0.1:8127/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "reasoning_effort": "low",
    "messages": [{"role": "user", "content": "What is 17 * 23? Reply with just the number."}],
    "temperature": 0.0,
    "max_tokens": 128
  }'

# OpenAI Vision (image_url, supports single & multi-image requests)
curl -s http://127.0.0.1:8127/v1/chat/completions \
  -H "Content-Type: application/json" \
  -d '{
    "model": "Qwen4-35B-A3B",
    "reasoning_effort": "off",
    "messages": [{
      "role": "user",
      "content": [
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,<BASE64_PNG>"}},
        {"type": "text", "text": "Briefly describe this image."}
      ]
    }],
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

- **Alibaba Qwen Team** — for releasing [`alibaba/Qwen4-35B-A3B`](https://huggingface.co/alibaba/Qwen4-35B-A3B) with its hybrid linear/full-attention Mixture-of-Experts architecture, 3D interleaved M-RoPE vision tower, multi-stream residual connections, per-layer embeddings, and built-in multi-token predictor.
- **Yaniv Leviathan, Matan Kalman, Yossi Matias & Charlie Chen, Sebastian Borgeaud, Geoffrey Irving, Jean-Baptiste Lespiau, Laurent Sifre, John Jumper** — [*Fast Inference from Transformers via Speculative Decoding*](https://arxiv.org/abs/2211.17192) and [*Accelerating Large Language Model Decoding with Speculative Sampling*](https://arxiv.org/abs/2302.01318) for mathematically lossless speculative rejection and residual sampling.
- **Apoorv Saxena (`@apoorvumang`)** — [*Prompt Lookup Decoding*](https://github.com/apoorvumang/prompt-lookup-decoding) for prompt-suffix drafting extended here with escalating verification.
- **Tri Dao** — [*FlashAttention-2*](https://arxiv.org/abs/2307.08691) for online-softmax tiled attention and split-memory decoding algorithms.
- **Songlin Yang & Yu Zhang** — [*Gated Delta Networks*](https://arxiv.org/abs/2412.06464) and [*Flash Linear Attention*](https://github.com/fla-org/flash-linear-attention) for chunked parallel linear-attention recurrence algorithms.
- **Ultima Forge (`@VTX_727`)** — [X benchmark discussion](https://x.com/VTX_727/status/2129959061118468563) motivating roofline-driven grouped Mixture-of-Experts prefill and Apple M5 matrix-tiling optimizations.
- **Evaluation & Agentic Optimization Playbooks:** Google DeepMind [`gBench`](https://github.com/google-deepmind/gbench) for Golden Set and Tier 2 evaluation; [Inference Optimisation Skill](https://github.com/sybil-solutions/inference-optimisation-skill) and [Move 37 Skill](https://github.com/DannyMac180/skills/tree/main/move-37) ([Attention Heads](https://www.attentionheads.ai/move-37)).

## License

[MIT + NO CLAUDE License (MITNC-1.0)](LICENSE) ([the-shop/mitnc](https://github.com/the-shop/mitnc)). Model weights remain subject to their respective upstream licenses.
