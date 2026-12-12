"""Decode-specialized 128-KV whole-tile pruning with fused candidate output.

One program per KV head/partition traverses a common fronted prefix first,
then its disjoint KV range. Only partition zero contributes prefix outputs;
the other partitions reuse its maximum without duplicating attention mass.
"""

from types import SimpleNamespace

import torch
import triton
import triton.language as tl


@triton.jit
def _decode(
    Q,
    K,
    V,
    Order,
    Out,
    LSE,
    Candidates,
    Stats,
    LogLambda,
    N: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    QS: tl.constexpr,
    KN: tl.constexpr,
    KH: tl.constexpr,
    VN: tl.constexpr,
    VH: tl.constexpr,
    COLLECT: tl.constexpr,
    CANDIDATES: tl.constexpr,
    SPLITS: tl.constexpr,
    PREFIX: tl.constexpr,
    BQ: tl.constexpr = 16,
    BK: tl.constexpr = 128,
    D: tl.constexpr = 128,
):
    h = tl.program_id(0)
    part = tl.program_id(1)
    nt: tl.constexpr = (N + BK - 1) // BK
    per_part: tl.constexpr = (nt + SPLITS - 1) // SPLITS
    group: tl.constexpr = HQ // HK
    rows = tl.arange(0, BQ)
    cols = tl.arange(0, BK)
    dims = tl.arange(0, D)
    q = tl.load(Q + (h * group + rows[:, None]) * QS + dims[None, :], rows[:, None] < group, other=0)
    pm = tl.full((BQ,), -float("inf"), tl.float32)
    m = tl.full((BQ,), -float("inf"), tl.float32)
    den = tl.full((BQ,), 0, tl.float32)
    acc = tl.full((BQ, D), 0, tl.float32)
    skipped = tl.full((), 0, tl.int32)
    visited = tl.full((), 0, tl.int32)
    for iteration in range(PREFIX + per_part):
        seed = iteration < PREFIX
        tile = tl.where(seed, iteration, part * per_part + iteration - PREFIX)
        active = (tile < nt) & (seed | (tile >= PREFIX))
        owned = active & ((~seed) | (part == 0))
        pos = tile * BK + cols
        page = tl.load(Order + pos, (pos < N) & active, other=0)
        k = tl.load(
            K + page[None, :] * KN + h * KH + dims[:, None], (pos[None, :] < N) & active, other=0
        )
        s = tl.dot(q, k) * (1.4426950408889634 / (D**0.5))
        s = tl.where((pos[None, :] < N) & (rows[:, None] < group) & active, s, -float("inf"))
        local = tl.max(s, 1)
        pm = tl.maximum(pm, local)
        keep = tl.sum(((rows < group) & (local - pm >= LogLambda)).to(tl.int32), 0) > 0
        visited += owned.to(tl.int32)
        if keep & owned:
            if CANDIDATES:
                idx = tl.argmax(s, 1, tie_break_left=True) + tile * BK
                tl.store(Candidates + (h * group + rows) * tl.cdiv(N, BK) + tile, idx, rows < group)
            next_m = tl.maximum(m, local)
            # Invalid packed Q rows must never feed NaNs into MMA.
            shift = tl.where(rows < group, next_m, 0.0)
            scale = tl.exp2(m - shift)
            p = tl.exp2(s - shift[:, None]).to(tl.bfloat16)
            v = tl.load(V + page[:, None] * VN + h * VH + dims[None, :], pos[:, None] < N, other=0)
            acc = acc * scale[:, None] + tl.dot(p, v)
            den = den * scale + tl.sum(p.to(tl.float32), 1)
            m = next_m
        elif owned:
            skipped += 1
            if CANDIDATES:
                tl.store(Candidates + (h * group + rows) * tl.cdiv(N, BK) + tile, -1, rows < group)
    tl.store(
        Out + (part * HQ + h * group + rows[:, None]) * D + dims[None, :],
        acc / tl.maximum(den[:, None], 1e-30),
        rows[:, None] < group,
    )
    if SPLITS > 1:
        tl.store(LSE + part * HQ + h * group + rows, m + tl.log2(den), rows < group)
    if COLLECT:
        tl.atomic_add(Stats, skipped.to(tl.int64), sem="relaxed")
        tl.atomic_add(Stats + 1, visited.to(tl.int64), sem="relaxed")
        if (h == 0) & (part == 0):
            tl.store(Stats + 2, BQ)
            tl.store(Stats + 3, BK)
            tl.store(Stats + 4, 1)
            tl.store(Stats + 5, BK // 16)


@triton.jit
def _merge(Partial, LSE, Out, HQ: tl.constexpr, SPLITS: tl.constexpr, BP: tl.constexpr):
    head = tl.program_id(0)
    parts = tl.arange(0, BP)
    dims = tl.arange(0, 128)
    lse = tl.load(LSE + parts * HQ + head, parts < SPLITS, other=-float("inf"))
    maximum = tl.max(lse, 0)
    weights = tl.exp2(lse - maximum)
    value = tl.load(
        Partial + (parts[:, None] * HQ + head) * 128 + dims[None, :], parts[:, None] < SPLITS, other=0
    )
    out = tl.sum(value * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(Out + head * 128 + dims, out)


class OurTriton:
    sparse = True

    def __init__(self, workspace=None, num_warps=4, collect_candidates=True, splits=1, prefix=0):
        self.workspace = workspace
        self.num_warps, self.collect_candidates = num_warps, collect_candidates
        self.splits, self.prefix = splits, prefix
        self.wrapper = None
        self.key = None

    def plan(self, batch, q_len, kv_len, hq=32, hkv=8, **kwargs):
        assert batch == q_len == 1 and hq // hkv <= 16
        key = (kv_len, hq, hkv)
        if key != self.key:
            self.wrapper = SimpleNamespace(
                _paged_kv_indices_buf=torch.arange(kv_len, device="cuda", dtype=torch.int32)
            )
            self.candidates = torch.empty(
                (hq, triton.cdiv(kv_len, 128)), device="cuda", dtype=torch.int32
            )
            self.partial = torch.empty((self.splits, hq, 128), device="cuda", dtype=torch.float32)
            self.lse = torch.empty((self.splits, hq), device="cuda", dtype=torch.float32)
            self.key = key

    def run(self, q, k, v, a=0.0, stats=None, out=None):
        import math

        if k.ndim == 4:
            k, v = k[:, 0], v[:, 0]
        n, h, hk = k.shape[0], q.shape[1], k.shape[1]
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        out = torch.empty_like(q) if out is None else out
        lam = math.log2(min(a / n, 0.999999)) if a > 0 else -float("inf")
        _decode[(hk, self.splits)](
            q,
            k,
            v,
            self.wrapper._paged_kv_indices_buf,
            out if self.splits == 1 else self.partial,
            self.lse,
            self.candidates,
            stats,
            lam,
            n,
            h,
            hk,
            q.stride(1),
            k.stride(0),
            k.stride(1),
            v.stride(0),
            v.stride(1),
            stats is not None,
            self.collect_candidates,
            self.splits,
            self.prefix,
            num_warps=self.num_warps,
        )
        if self.splits > 1:
            _merge[(h,)](
                self.partial, self.lse, out, h, self.splits, triton.next_power_of_2(self.splits)
            )
        return out
