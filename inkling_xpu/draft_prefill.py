"""Mix draft context taps without materializing a stacked FP32 tensor."""

import torch
import triton
import triton.language as tl


@triton.jit
def _mix_context_taps(A, B, C, H, Mix, Out, count, offset, layer: tl.constexpr, block: tl.constexpr):
    index = tl.program_id(0) * block + tl.arange(0, block)
    live = index < count
    source = index + offset
    x0 = tl.load(A + source, live, 0).to(tl.float32) * tl.load(Mix + layer * 4)
    x1 = tl.load(B + source, live, 0).to(tl.float32) * tl.load(Mix + layer * 4 + 1)
    x2 = tl.load(C + source, live, 0).to(tl.float32) * tl.load(Mix + layer * 4 + 2)
    x3 = tl.load(H + source, live, 0).to(tl.float32) * tl.load(Mix + layer * 4 + 3)
    # Match the left-to-right FP32 reduction over the four taps in the XPU fallback.
    tl.store(Out + index, ((x0 + x1) + x2) + x3, live)


def mix_context_taps(features, weights, layer, limit):
    rows, width = features[-1].shape
    length = min(limit, rows)
    output = torch.empty((length, width), dtype=torch.float32, device=features[-1].device)
    _mix_context_taps[(triton.cdiv(length * width, 512),)](
        *features, weights, output, length * width, (rows - length) * width, layer, 512,
        num_warps=8, enable_fp_fusion=False,
    )
    return output
