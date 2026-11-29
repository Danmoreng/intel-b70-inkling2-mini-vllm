"""Project attention inputs and outputs via native ESIMD XMX INT8 DPAS."""

import torch
import torch.nn.functional as F


class GroupedQKV:
    def __init__(self, projections, splits):
        weights = []
        scales = []
        self.widths = []
        self.bounds = [0]
        self.splits = splits
        for projection in projections:
            if projection.alpha is not None or projection.K != 2304:
                raise ValueError("The grouped QKV kernel requires group-32 INT8 target projections")
            n, k = projection.N, projection.K
            pad = -n % 16
            q = F.pad(projection.q[0], (0, 0, 0, pad))
            s = F.pad(projection.s[0], (0, 0, 0, pad))
            weights.append(q.reshape(-1, 16, k // 32, 8, 4).permute(0, 2, 3, 1, 4))
            scales.append(s.reshape(-1, 16, k // 32).transpose(1, 2))
            self.widths.append(n)
            self.bounds.append(self.bounds[-1] + n + pad)
        self.weights = torch.cat(weights).contiguous()
        self.scales = torch.cat(scales).contiguous()

    def __call__(self, query, key, value):
        if query.shape[0] > 8:
            outputs = [self.project(q, k_in, v_in) for q, k_in, v_in in
                       zip(query.split(8), key.split(8), value.split(8), strict=True)]
            out = torch.cat(outputs)
        else:
            out = self.project(query, key, value)
        return [out.narrow(1, offset, width) for offset, width in zip(self.bounds, self.widths)]

    def project(self, query, key, value):
        _, k, v, n = self.bounds
        rows = query.shape[0]
        splits = 4 if rows <= 2 else 1 if self.splits == 2 else self.splits
        return torch.ops.inkling_qkv.dense(
            query.contiguous(),
            key.contiguous(),
            value.contiguous(),
            self.weights,
            self.scales,
            n,
            k,
            v,
            splits,
            True,
        )


class GroupedLinear:
    """Single group-32 INT8 projection using ESIMD XMX DPAS for small decode/verify batches."""

    def __init__(self, projection, splits=6):
        if projection.alpha is not None or projection.K % 32 != 0:
            raise ValueError("GroupedLinear requires group-32 INT8 projections")
        self.width = projection.N
        self.N = projection.N
        self.K = projection.K
        self.alpha = None
        self.splits = splits
        n, k = projection.N, projection.K
        pad = -n % 16
        q = F.pad(projection.q[0], (0, 0, 0, pad))
        s = F.pad(projection.s[0], (0, 0, 0, pad))
        self.weights = q.reshape(-1, 16, k // 32, 8, 4).permute(0, 2, 3, 1, 4).contiguous()
        self.scales = s.reshape(-1, 16, k // 32).transpose(1, 2).contiguous()

    @classmethod
    def from_bf16(cls, weight: torch.Tensor, splits=6):
        n, k = weight.shape
        if k % 32 != 0:
            raise ValueError("GroupedLinear.from_bf16 requires K divisible by 32")
        g = weight.float().view(n, k // 32, 32)
        sc = g.abs().amax(-1).clamp(min=1e-12) / 127.0
        q = torch.round(g / sc[..., None]).clamp(-127, 127).to(torch.int8).view(n, k)
        s = sc.to(torch.float16).view(n, k // 32)
        obj = cls.__new__(cls)
        obj.width = n
        obj.N = n
        obj.K = k
        obj.alpha = None
        obj.splits = splits
        pad = -n % 16
        if pad:
            q = F.pad(q, (0, 0, 0, pad))
            s = F.pad(s, (0, 0, 0, pad))
        obj.weights = q.reshape(-1, 16, k // 32, 8, 4).permute(0, 2, 3, 1, 4).contiguous()
        obj.scales = s.reshape(-1, 16, k // 32).transpose(1, 2).contiguous()
        return obj

    def __call__(self, x):
        if x.shape[0] > 8:
            return torch.cat([self.project(chunk) for chunk in x.split(8)])
        return self.project(x)

    def project(self, x):
        return torch.ops.inkling_qkv.single(
            x.contiguous(),
            self.weights,
            self.scales,
            self.width,
            self.splits,
            True,
        )
