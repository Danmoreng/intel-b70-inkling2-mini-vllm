# Inkling 2 Mini EXL3 R12 single-client context sweep at 180 W

Measured on 30 November 2026 on one Intel Arc Pro B70 with one serving slot, adaptive DSpark-7, FP8 KV and the pinned Grant EXL3 checkpoint. The run used the same runtime image, engine files and settings as the 29 November pilot.

The sweep replays all 37 measured source-review requests and eight warmups from the single-client portion of R12. Requests use `T=1.0`, `top_p=0.95`, `top_k=20`, thinking disabled and 1,024 output tokens. Every measured request starts with an uncached prefix. Prompt hashes, request settings and actual token counts were checked against the archived requests.

37 of 37 measured requests returned visible output. All 37 measurements are in the data file. The chart and throughput medians use the requests that returned visible output.

![Cold prefill and active decode across nine actual Inkling input lengths, with the 23 November R12 decode baseline in gray.](r12-single-client.png)

All three lines use the same 37 requests. The table reports the 30 November throughput and time to first token.

| Actual input tokens, median | Input range | Visible / run | Cold prefill (tok/s) | Active decode (tok/s) | First token (s) |
| ---: | ---: | ---: | ---: | ---: | ---: |
| 625 | 595–629 | 5 / 5 | 2,571 | 101.24 | 0.28 |
| 2,337 | 2,307–2,578 | 5 / 5 | 3,493 | 93.84 | 0.71 |
| 5,292 | 4,980–5,514 | 5 / 5 | 3,541 | 99.76 | 1.54 |
| 9,526 | 8,889–10,556 | 5 / 5 | 3,416 | 97.99 | 2.82 |
| 20,134 | 16,654–21,554 | 5 / 5 | 3,305 | 95.88 | 6.50 |
| 39,087 | 35,914–40,688 | 5 / 5 | 3,168 | 89.83 | 12.39 |
| 77,274 | 76,266–78,242 | 3 / 3 | 2,931 | 83.38 | 26.46 |
| 154,584 | 153,813–156,055 | 3 / 3 | 2,535 | 67.54 | 61.15 |
| 230,861 | 230,861 | 1 / 1 | 2,246 | 60.67 | 103.04 |

Rates and first-token latencies are medians for each group. The longest context is a single measured request.

[Per-request measurements](r12-single-client.json) · [Archived R12 method and replay commands](../2026-11-23/serving/README.md#compare-inkling-revisions-on-the-same-context-sweep) · [Earlier Django and SymPy coding sweep](../2026-11-29/README.md)

The full sweep used `--single-client-sweep --record-empty-output`. The second flag retains empty API replies for accounting and preserves the frozen requests. The plot records throughput for visible replies.

```bash
uv run --with matplotlib==3.11.2 python scripts/plot-matched-serving.py \
  --input benchmarks/2026-11-30/r12-single-client.json \
  --decode-baseline benchmarks/2026-11-23/serving/waves.json \
  --output benchmarks/2026-11-30/r12-single-client.png
```
