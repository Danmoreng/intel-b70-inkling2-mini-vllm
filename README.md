# Inkling 2 Mini on Intel Arc Pro B70

Run **Inkling 2 Mini on one 32 GB Intel Arc Pro B70** with a **262,144-token context window**, vision and tool calling. The repository provides the vLLM adapter, native Intel XPU kernels and launch scripts for an OpenAI-compatible server. The measured 180 W profile uses 4-bit EXL3 weights and adaptive DSpark speculative decoding.

## Current profile

| | Optimized configuration |
| --- | --- |
| Hardware | One Arc Pro B70, 32 GB. Standard card limit 180 W. |
| Model | 4-bit EXL3 experts, BF16 dense weights. [Pinned checkpoint](https://huggingface.co/grant-ai/Inkling-2-Mini-EXL3-4bpw/tree/c266f76b68429255e1d6ec151d0aa15f48f6abcc) |
| Runtime | vLLM 0.33.0 and PyTorch 2.15.0+xpu |
| Context and cache | 262,144 input and output tokens per request, shared FP8 KV pool, automatic prefix reuse |
| Serving | Two active requests in the Observatory, up to four in the standalone worker. Prefill chunks of 6,144 tokens and up to seven DSpark proposals per request per round. |
| API | Chat, images, streamed tool calls and completions at `http://127.0.0.1:8093/v1`. Model ID `inkling2-mini-exl3-b70`. |

## Long-context performance at 180 W

On the 29 November 2026 optimized EXL3 stack (adaptive DSpark-7, compact 128-GRF EXL3 verification, streaming XMX INT8 dense/DSpark projections, native SYCL Markov proposer and top-256 shortlist, and SLM-shared XMX attention), a single client sweeps coding prompts from **2,048** up to **261,120 input tokens** (`+1,024` output = exact **262,144** window) at **180 W** on the two-slot vision-enabled worker:

- **Adaptive DSpark-7 decode (`T=0.6`, 1,024 tokens, 2-seed mean):** **165.9 tok/s** at 4K, **161.1 tok/s** at 8K, **134.4 tok/s** at 64K (**134.3 tok/s** across a 6-seed Django/SymPy 64K suite, **137.4 tok/s** warmed), **122.1 tok/s** at 128K and **115.7 tok/s** at 256K.
- **Ordinary decode (`T=0.6`, 256 tokens, seed 42):** **70.8 tok/s** at 2K, **69.2 tok/s** at 8K, **60.3 tok/s** at 64K, **53.1 tok/s** at 128K and **43.6 tok/s** at 256K.
- **Cold prefill & prefix reuse:** **3,566 tok/s** at 2K, **2,997 tok/s** at 64K and **2,141 tok/s** at 256K; warm prefix hits return the first token in **8–153 ms** across the entire 2K–256K range.

[29 Nov 2026 coding sweep and 64K Pi verification](benchmarks/2026-11-29/README.md) · [Archived R12 sweep and replay method](benchmarks/2026-11-23/serving/README.md) · [Maximum-context check](benchmarks/2026-11-23/prefill-180w/README.md) · [Prefix-cache fix](benchmarks/2026-11-23/prefix-cache/README.md)

### R12 single-client replay at 180 W

The full R12 sweep replayed 37 frozen source-review requests across nine context groups with one slot, `T=1.0`, and 1,024 generated tokens per request. The upper panel shows median cold prefill on 30 November. The lower panel compares active decode with the archived 23 November build (gray) on the same requests. Actual Inkling input counts span 625 to 230,861 tokens, with one observation at the longest context.

![Cold prefill and active decode versus actual input length on the 30 November Inkling build, with the 23 November R12 decode baseline in gray.](benchmarks/2026-11-30/r12-single-client.png)

[Full R12 sweep and method](benchmarks/2026-11-30/README.md) · [Per-request measurements](benchmarks/2026-11-30/r12-single-client.json)

## Concurrent serving at 180 W

The Observatory serves **two requests at once** with adaptive DSpark B7. Additional arrivals queue until a slot and sufficient KV cache are available. The table below replays the exact R12 4K code-review workload on a four-slot worker at **180 W**, comparing the **29 November optimized DSpark B7** stack against the **23 November baseline** (DSpark B7 and ordinary decode). Rates are output tokens per second, measured only while every request is decoding.

| Active requests | 29 Nov DSpark B7 total | Per request | Total vs. 1 | 23 Nov DSpark B7 total (per req.) | 23 Nov Ordinary total (per req.) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **95.8** | **95.8** | 1.00× | 82.8 (82.8) | 58.5 (58.5) |
| 2 | **115.0** | **57.5** | 1.20× | 94.6 (47.3) | 93.9 (46.9) |
| 3 | **118.1** | **39.4** | 1.23× | 101.8 (33.9) | 112.6 (37.5) |
| 4 | **116.6** | **29.1** | 1.22× | 106.3 (26.6) | 122.3 (30.6) |

The 29 November optimizations raise pure concurrent DSpark decode by **+15.7%** at 1 request (`82.8 → 95.8 tok/s`), **+21.6%** at 2 requests (`94.6 → 115.0 tok/s`), **+16.0%** at 3 requests (`101.8 → 118.1 tok/s`), and **+9.7%** at 4 requests (`106.3 → 116.6 tok/s`).

![Archived 23 November pure decode baseline at 180 W. Combined and mean per-request output throughput for one to four simultaneous requests.](benchmarks/2026-11-23/batching/serving-4k.png)

Each request used a nominal 4K code-review prompt and generated 1,024 sampled tokens. Values are medians of five measured waves at one request and three at each higher concurrency. [29 Nov per-wave DSpark data](benchmarks/2026-11-29/batching-dspark-4slot.json) · [23 Nov baseline method, 2-slot Observatory retest and reproduction commands](benchmarks/2026-11-23/batching/README.md)

## Peak throughput at 230 W

With **8,192 uncached input tokens**, median engine prefill rose from **3,281 tok/s at 180 W** to **3,656 tok/s at 230 W** over 12 runs per limit. The fastest decode was **199.9 tok/s** expanding a synthetic zero matrix. Updating 64 API routes reached **166.7 tok/s**. [Peak chart](benchmarks/2026-11-23/serving/inkling-peak-throughput.png) · [Measurements, prompts and engine settings](benchmarks/2026-11-23/peak-throughput/README.md)

## Build and serve

Start with Linux, Docker and a working B70 render node. Follow the setup guide to prepare the builder and runtime images and download the pinned EXL3 weights. Power limits are set on the host. [Setup and checkpoint download](docs/SETUP.md)

From the repository root, build and check the kernels once, then launch the optimized profile with vision enabled.

```bash
bash scripts/check-sycl.sh
bash scripts/check-sycl.sh exl3
INKLING2_EXL3_TILE_ROWS=32 bash scripts/check-sycl.sh exl3 --tokens 256 512
INKLING2_EXL3_TILE_ROWS=32-64-mcg-m4 bash scripts/check-sycl.sh exl3 --small-dpas --tokens 1 2 3 4 8 47 2047 2048 2129 6144
bash scripts/check-sycl.sh paged-fused
bash scripts/check-sycl.sh paged-batch
bash scripts/build-loop-control.sh

INKLING2_MAX_SEQS=2 INKLING2_PREFILL_PROFILE=optimized INKLING2_VISION=1 INKLING2_VISION_FUSED_QKV=1 \
  INKLING2_PAGED_VERIFY_OPTIMIZED=1 INKLING2_FUSE_PAGED_GATE=1 INKLING2_DSPARK_SPLIT_CANDIDATES=1 \
  INKLING2_DRAFT_PREFILL_TAPS=1 bash scripts/serve-coding-agent.sh dspark
```

Once the server is ready, check it from a second terminal.

```bash
curl -fsS http://127.0.0.1:8093/health
curl -fsS http://127.0.0.1:8093/v1/models
```

The same launcher accepts `ordinary` for decoding without a drafter. A separate llama.cpp recipe runs the Unsloth GGUF checkpoint. [llama.cpp setup](docs/SETUP.md#llamacpp-and-dspark)

The optimized DSpark profile supports `INKLING2_DSPARK_SPLIT_CANDIDATES=1` for the candidate split counts in single-request FP8 verification. Set `INKLING2_FUSE_PAGED_GATE=1` to apply the FP32 attention gate inside the native parallel merge on the single-request paged XMX path. Build the loop-control library before enabling the fusion. The two switches are independent and accept `0` to restore the previous paths.

Set `INKLING2_PAGED_VERIFY_OPTIMIZED=1` to use strided FP8 unpacking and wider gated merge tiles on the single-request paged XMX path. Build the `paged-batch` and loop-control libraries before enabling it. At 64K and 180 W, the new path improved warm decode by 0.7–0.8% across three archived coding prompts. Both paths generated the same 1,024 tokens and accepted the same drafts on every comparison.

Set `INKLING2_DSPARK_ADAPTIVE=0` with `INKLING2_DRAFT_MAX=7` to try fixed-width DSpark. For requests without a forced output grammar, vLLM uses the draft IDs already on the GPU and the scheduler reserves a fixed number of positions. In a warm 8K coding replay on the B70 at 180 W, skipping the proposal-ID copy increased decode from 124.3 to 125.3 tok/s with identical 1,024-token outputs. In the corresponding 64K same-process comparison it raised decode from 93.31 to 93.80 tok/s, with identical output and draft-acceptance counts across both modes. The launcher defaults to adaptive DSpark.

For code-oriented DSpark sessions, `scripts/build-dspark-vocabulary.py` can make a token-frequency profile from tracked files in local code repositories. Set `INKLING2_DRAFT_VOCAB_LIMIT=32768` and `INKLING2_DRAFT_VOCAB_PROFILE=/lab/path/to/profile.json` to restrict the draft projection. The selector includes special tokens and prompt vocabulary. Ordinary decode, target verification and jointly drafted requests use the complete head. At 180 W the reduced projection improved most coding replays, with a throughput regression on one 64K prompt when draft acceptance fell.

## Coding and vision results

| Workload | Result |
| --- | --- |
| Ten blind Pi coding repairs | Adaptive Inkling passed 7/10 and returned all seven before the deadline. [Tasks, grading and Qwen comparison](benchmarks/2026-11-22/quality/README.md) |
| Long-context Django repair | Both seeds passed from 240,518 initial tokens with Pi retaining 4,096 recent tokens during compaction. [Settings and test results](benchmarks/2026-11-22/quality/long-pi.md) |
| Screenshots and tools | A Pi browser session read a randomized screenshot. A separate image-and-text request retrieved its target at 240,006 input tokens. [Vision checks](benchmarks/2026-11-22/vision/README.md) |
| Three Vue apps built with Pi | Inkling passed 43/44 browser and build checks on first submission. Qwen passed 42/44. [Results and screenshots](benchmarks/2026-11-23/pi-browser-comparison/README.md) |

[Benchmark archive](benchmarks/) · [Kernel patches](patches/) · [Third-party notices](NOTICE.md)
