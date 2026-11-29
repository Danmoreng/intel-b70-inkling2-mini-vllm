# Inkling 2 Mini EXL3 — 2K to 256K Coding Context Sweep & Decode Optimizations (180 W)

Measured on **29 November 2026** on one **32 GB Intel Arc Pro B70** capped at **180 W**, running **vLLM 0.33.0 XPU** (`262,144` context window, FP8 E4M3 global KV cache, 2 serving slots, vision enabled, 6,144-token prefill chunks, adaptive probabilistic DSpark-7 with block verification).

![Inkling 2 Mini long-context coding throughput at 180 W across 2K to 256K tokens](context-sweep-180w.png)

## Context sweep summary (2K – 256K, 180 W)

Each context point constructs a realistic coding prompt from archived Django and SymPy repository snapshots ending with the same 2,048-token coding task. Each length runs one uncached cold prefill (16 output tokens, measuring cold prefill rate and cold TTFT while populating the prefix cache) followed by warm prefix-cached decoding at `temperature=0.6`, `top_p=1.0`, `top_k=-1`, `ignore_eos=True`:

- **Adaptive DSpark-7:** two independent 1,024-token continuations (`seeds 42, 43`, mean reported; whiskers show the 2-seed range).
- **Ordinary decode (no drafter):** one 256-token continuation (`seed 42`).
- **256K point:** `261,120` input + `1,024` output = **`262,144` tokens** (exact full window).

| Context | Input tokens | Cold prefill (tok/s) | Cold TTFT (s) | Warm prefix TTFT (ms) | DSpark-7 decode (tok/s) | Ordinary decode (tok/s) | Speedup | Round (ms) | Mean AL | Energy (J/tok) |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 2K | 2,048 | 3,566 | 0.58 | 8 | 126.5 | 70.8 | 1.79× | 30.56 | 3.95 | 1.48 |
| 4K | 4,096 | 3,522 | 1.17 | 10 | 165.9 | 70.2 | 2.36× | 30.48 | 5.09 | 1.09 |
| 8K | 8,192 | 2,874\* | 2.86 | 11 | 161.1 | 69.2 | 2.33× | 29.89 | 4.83 | 1.12 |
| 16K | 16,384 | 3,365 | 4.88 | 18 | 109.4 | 67.5 | 1.62× | 27.81 | 3.05 | 1.67 |
| 32K | 32,768 | 3,221 | 10.21 | 33 | 133.5 | 65.0 | 2.05× | 31.34 | 4.27 | 1.42 |
| 64K | 65,536 | 2,997 | 21.91 | 57 | 134.4 | 60.3 | 2.23× | 33.92 | 4.58 | 1.34 |
| 128K | 131,072 | 2,644 | 49.66 | 96 | 122.1 | 53.1 | 2.30× | 36.63 | 4.48 | 1.47 |
| 192K | 196,608 | 2,362 | 83.33 | 134 | 102.6 | 47.7 | 2.15× | 39.01 | 4.04 | 1.78 |
| 256K | 261,120 | 2,141 | 122.12 | 153 | 115.7 | 43.6 | 2.65× | 44.91 | 5.22 | 1.56 |

\* The 8K cold pass is the first request crossing the 6,144-token prefill chunk boundary on a fresh worker, including one-time kernel JIT compilation.

Raw summary JSON files: [context-sweep-dspark.json](context-sweep-dspark.json) · [context-sweep-ordinary.json](context-sweep-ordinary.json)

The throughput ratio in the coding sweep uses the two output budgets described above. It includes the effects of continuation length and seed selection.

## R12 single-client pilot

The optimized build replayed three groups from the 23 November R12 source-review archive at 180 W, with one slot, `T=1.0`, `top_p=0.95`, `top_k=20`, and 1,024 output tokens per request. Each measured request used an uncached prompt. The replay verifier checked all nine requests against the archive by prompt hash, request settings including the seed, and actual input and output token counts. Context labels are medians across the requests in each group. The longest context has one measured request.

![Cold prefill and active decode on the optimized Inkling build with frozen R12 source-review requests.](r12-single-client.png)

[Per-request measurements](r12-single-client.json) · [R12 data and replay setup](../2026-11-23/serving/README.md#compare-inkling-revisions-on-the-same-context-sweep)

```bash
uv run --with matplotlib==3.11.2 python scripts/plot-matched-serving.py \
  --input benchmarks/2026-11-29/r12-single-client.json \
  --output benchmarks/2026-11-29/r12-single-client.png
```

## Concurrent 4-slot R12 4K replay (180 W)

Replaying the identical 23 November R12 4K code-review batching suite (`bench-serving-matrix.py --batching-4k`, `reasoning_effort=none`, 1,024 sampled output tokens, 4 slots, vision enabled) on the 29 November optimized DSpark B7 stack:

| Active requests | 29 Nov DSpark B7 total (tok/s) | Per request (tok/s) | Total vs. 1 | 23 Nov DSpark B7 total (tok/s) | Gain |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 1 | **95.8** | **95.8** | 1.00× | 82.8 | +15.7% |
| 2 | **115.0** | **57.5** | 1.20× | 94.6 | +21.6% |
| 3 | **118.1** | **39.4** | 1.23× | 101.8 | +16.0% |
| 4 | **116.6** | **29.1** | 1.22× | 106.3 | +9.7% |

Per-wave raw data: [batching-dspark-4slot.json](batching-dspark-4slot.json)

## Summary of November 29 decode optimizations (`69c8296` → `ca71f63`)

All improvements preserve the **EXL3 4-bit** expert format, **262,144-token** context, **FP8 E4M3** global KV cache, **2 serving slots**, **vision**, and lossless target verification:

| Optimization | Key mechanism | Measured impact (180 W) |
| --- | --- | --- |
| **Shared EXL3 Hadamard + zero-copy prep** (`68fd474`, `2e5a5e1`) | Direct FP32 decode input, pre-cast target norms, fused FP8 KV store, widened local SWA merge (`Packs=4`) | +5.1% greedy / +4.7% sample |
| **ESIMD XMX INT8 dense & fused loop kernels** (`3fb44ca`, `f85e062`) | Streaming XMX INT8 DPAS for `o_proj` & `grouped_qkv`, single-kernel `depth_mix`, grid-parallel zero-spill `control_many` | +15.9% cumulative greedy (`−5.7 ms/rd`) |
| **Native SYCL DSpark + INT8 draft layers** (`1724665`, `c41ae3c`, `299c6bd`) | Fused 7-step Markov RNN + MurmurHash3 Gumbel-Max + sparse O(K) logits cache; group-32 INT8 XMX DPAS for all 3 DSpark layers (**−248 MB VRAM**) & shared LM/draft head; native 12-bit histogram `dspark_topk256` (4.76× faster) | +21.8% cumulative greedy, 100% parity |
| **Compact 128-GRF `MB=4` EXL3 verification & `M=1` regions** (`9e63585`, `c9ed999`) | Zero-SLM L1-blocked shared Hadamard inputs, `decode_mcg_regions`, adaptive `dpas<8, 1/2/4>` for 4–8 verify rows + `M=1` register-region MCG | 8K greedy `132.9`, 64K greedy `107.5 tok/s` |
| **Cooperative SLM-shared XMX attention** (`83f12fe`, `ca71f63`) | 8 KB SLM tile sharing across query tiles in `PagedXmx<3..8>` (`splits=64`, 455 GB/s incl. merge), SLM-shared `local_xmx` (`splits=48`), and exact FP16 `draft_global_xmx_fp16` (`splits=32`, 566 GB/s incl. merge) | **8K greedy `136.4 tok/s` (`32.0 ms/rd`, +33.0% vs. baseline)**; **64K 6-seed sample `134.3 tok/s` (warm `137.4`, `34.6 ms/rd`)** |

## End-to-end qualification (180 W, `ca71f63`)

- **SYCL parity suites:** `scripts/check-sycl.sh paged-batch` and `INKLING2_EXL3_TILE_ROWS=32-64-mcg-m4 bash scripts/check-sycl.sh exl3 --small-dpas --tokens 1 2 3 4 8` all passed.
- **Prefix cache, 2-slot concurrency, vision & full 262K window:** 8K and 64K cold/warm prefix cache hits exact (`token_ids` identical); 2 concurrent requests passed; vision smoke check passed; full `262,016 + 128 = 262,144` cold capacity test passed at `84.4 tok/s`.
- **Real 64K Pi Coding Agent tasks (`temperature=0.6`, auto-compaction):**
  - `django__django-14631`: completed cleanly (`118.9 tok/s` active decode, **119/119** official Django tests passed).
  - `django__django-14238`: completed cleanly (`123.8 tok/s` active decode, `24.8 s` wall time, **41/41** official Django tests passed).
