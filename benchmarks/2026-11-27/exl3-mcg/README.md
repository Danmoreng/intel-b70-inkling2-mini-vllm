# MCG reconstruction on Arc Pro B70 at 180 W

The large EXL3 expert kernels now have an alternate MCG decoder that reads
the transformed 32-bit state as interleaved FP16 values. Both paths perform
the same FP16 addition. The alternate decoder is used by the large prefill
tiles. The small verification tiles use the existing implementation.

Captured Grant expert inputs were bit-identical across 20 fixtures from
layers 0 and 11. The 2,048-, 3,049-, and 6,144-row replay calls took 5.6%,
4.6%, and 4.7% less time.

## Serving

The two Grant EXL3 vLLM 0.33 workers ran at a fixed 180 W power cap with the
same CPU affinity and JIT warmup. Each pair used the same tokens from a
recorded Pi coding session. The cold requests used a fresh cache salt.
Two subsequent requests reused that prefix and generated 1,024 tokens each.
The table reports the second warm decode.

| Coding prefix | Cold prefill before | Cold prefill after | Warm decode before | Warm decode after |
|---|---:|---:|---:|---:|
| Django 8K | 2.516 s | 2.445 s | 120.56 t/s | 120.45 t/s |
| Django 64K | 22.233 s | 21.645 s | 117.72 t/s | 117.50 t/s |
| SymPy 8K | 2.502 s | 2.432 s | 99.79 t/s | 99.30 t/s |
| SymPy 64K | 22.094 s | 21.548 s | 128.71 t/s | 128.38 t/s |

Both 1,024-token completions matched the control on each fixture. Native Pi
ran a fresh Django-14631 task to a regular finish with automatic compaction
enabled. The patch passed both issue tests and 117 regression checks in an
independent evaluation.

## Build

```sh
INKLING2_EXL3_TILE_ROWS=32-64-mcg bash scripts/check-sycl.sh exl3 --small-dpas --tokens 1 4 7 8 47 2048 6144
```

Select the result with
`INKLING2_EXL3_MOE_LIB=/lab/.work/build/inkling2-exl3-moe-mb32-64-mcg.so`.
The previous library is `/lab/.work/build/inkling2-exl3-moe-mb32-64.so`.
