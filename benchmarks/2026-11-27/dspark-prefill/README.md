# DSpark prefill tap mixing on Arc Pro B70 at 180 W

Large prefill chunks mix their four draft context taps directly from the
source tensors. The Triton kernel uses the same left-to-right FP32 additions
as the Torch reduction. The existing RMS normalization and KV projections
consume that result. Set `INKLING2_DRAFT_PREFILL_TAPS=1` to enable the path.

| Chunk tokens | Torch peak extra memory | Fused sum peak extra memory | Torch latency | Fused sum latency |
|---:|---:|---:|---:|---:|
| 2,048 | 166.8 MiB | 58.8 MiB | 1.93 ms | 0.87 ms |
| 6,144 | 490.8 MiB | 166.8 MiB | 4.24 ms | 1.87 ms |

The isolated check uses the four real Grant mixing vectors with seeded
input taps. All final BF16 features match. Peak allocation is relative to
the tensors already resident at the start of the isolated test.

An alternating same-process server comparison used frozen 8K and 64K
Django and SymPy coding prompts. Once warmed, its median candidate reduced
the cold prefill time by roughly 0.1–0.6% relative to the trailing control.
All four pairs of 1,024-token completions matched token for token, including
draft acceptance. The warmed decode rates differed by at most 0.5%.

The release configuration with both prefill improvements completed a native
Pi Django-14631 repair with automatic compaction enabled. Its patch passed
both issue checks and all 117 regression checks in an independent evaluation.
