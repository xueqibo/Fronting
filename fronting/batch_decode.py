"""Ragged batch decode and stable per-sequence logical KV fronting.

Physical cache is contiguous NHD [batch, capacity, kv_heads, head_dim].
Every core CTA handles one KV head and the same fixed-size partition as FA2.
"""

import math

import flashinfer
import numpy as np
import torch
import triton
import triton.language as tl

from fronting.blasst_fa2 import VARIANT, PagedFA2


@triton.jit
def append_cache(
    KNew,
    VNew,
    K,
    V,
    Lengths,
    CAP: tl.constexpr,
    HK: tl.constexpr,
    KBS: tl.constexpr,
    KHS: tl.constexpr,
    VBS: tl.constexpr,
    VHS: tl.constexpr,
    D: tl.constexpr = 128,
):
    b = tl.program_id(0)
    h = tl.program_id(1)
    d = tl.arange(0, D)
    n = tl.load(Lengths + b)
    k = tl.load(KNew + b * KBS + h * KHS + d)
    v = tl.load(VNew + b * VBS + h * VHS + d)
    dst = ((b * CAP + n) * HK + h) * D + d
    tl.store(K + dst, k)
    tl.store(V + dst, v)


@triton.jit
def decode_batch(
    Q,
    K,
    V,
    Order,
    Lengths,
    Seq,
    Part,
    Partial,
    LSE,
    Candidates,
    Stats,
    LogLambda,
    CAP: tl.constexpr,
    HQ: tl.constexpr,
    HK: tl.constexpr,
    QBS: tl.constexpr,
    QHS: tl.constexpr,
    MAX_PARTS: tl.constexpr,
    MAX_TILES: tl.constexpr,
    PART_TILES: tl.constexpr,
    PREFIX: tl.constexpr,
    COLLECT: tl.constexpr,
    STATS_BY_ROW: tl.constexpr,
    BQ: tl.constexpr = 16,
    BK: tl.constexpr = 128,
    D: tl.constexpr = 128,
):
    h, job = tl.program_id(0), tl.program_id(1)
    b, part = tl.load(Seq + job), tl.load(Part + job)
    n = tl.load(Lengths + b)
    nt = tl.cdiv(n, BK)
    per = PART_TILES if PART_TILES > 0 else nt
    group: tl.constexpr = HQ // HK
    rows, cols, dims = tl.arange(0, BQ), tl.arange(0, BK), tl.arange(0, D)
    q = tl.load(
        Q + b * QBS + (h * group + rows[:, None]) * QHS + dims[None, :], rows[:, None] < group, other=0
    )
    pm = tl.full((BQ,), -float("inf"), tl.float32)
    m = tl.full((BQ,), -float("inf"), tl.float32)
    den = tl.full((BQ,), 0, tl.float32)
    acc = tl.full((BQ, D), 0, tl.float32)
    skipped, visited = tl.full((), 0, tl.int32), tl.full((), 0, tl.int32)
    for iteration in range(PREFIX + per):
        seed = iteration < PREFIX
        tile = tl.where(seed, iteration, part * per + iteration - PREFIX)
        active = (tile < nt) & (seed | (tile >= PREFIX))
        owned = active & ((~seed) | (part == 0))
        pos = tile * BK + cols
        page = tl.load(Order + b * CAP + pos, (pos < n) & active, other=0)
        k = tl.load(
            K + (page[None, :] * HK + h) * D + dims[:, None], (pos[None, :] < n) & active, other=0
        )
        s = tl.dot(q, k) * (1.4426950408889634 / (D**0.5))
        s = tl.where((pos[None, :] < n) & (rows[:, None] < group) & active, s, -float("inf"))
        local = tl.max(s, 1)
        pm = tl.maximum(pm, local)
        keep = tl.sum(((rows < group) & (local - pm >= LogLambda)).to(tl.int32), 0) > 0
        visited += owned.to(tl.int32)
        if keep & owned:
            idx = tl.argmax(s, 1, tie_break_left=True) + tile * BK
            tl.store(Candidates + b * HQ * MAX_TILES + (h * group + rows) * nt + tile, idx, rows < group)
            next_m = tl.maximum(m, local)
            shift = tl.where(rows < group, next_m, 0.0)
            scale = tl.exp2(m - shift)
            p = tl.exp2(s - shift[:, None]).to(tl.bfloat16)
            v = tl.load(V + (page[:, None] * HK + h) * D + dims[None, :], pos[:, None] < n, other=0)
            acc = acc * scale[:, None] + tl.dot(p, v)
            den = den * scale + tl.sum(p.to(tl.float32), 1)
            m = next_m
        elif owned:
            skipped += 1
            tl.store(Candidates + b * HQ * MAX_TILES + (h * group + rows) * nt + tile, -1, rows < group)
    offset = ((b * MAX_PARTS + part) * HQ + h * group + rows[:, None]) * D + dims[None, :]
    tl.store(Partial + offset, acc / tl.maximum(den[:, None], 1e-30), rows[:, None] < group)
    tl.store(LSE + (b * MAX_PARTS + part) * HQ + h * group + rows, m + tl.log2(den), rows < group)
    if COLLECT:
        stat_offset = b * 2 if STATS_BY_ROW else 0
        tl.atomic_add(Stats + stat_offset, skipped.to(tl.int64), sem="relaxed")
        tl.atomic_add(Stats + stat_offset + 1, visited.to(tl.int64), sem="relaxed")


@triton.jit
def merge_batch(
    Partial,
    LSE,
    NumParts,
    Out,
    HQ: tl.constexpr,
    MAX_PARTS: tl.constexpr,
    BP: tl.constexpr,
    D: tl.constexpr = 128,
):
    b, head = tl.program_id(0), tl.program_id(1)
    parts, dims = tl.arange(0, BP), tl.arange(0, D)
    n = tl.load(NumParts + b)
    lse = tl.load(LSE + (b * MAX_PARTS + parts) * HQ + head, parts < n, other=-float("inf"))
    weights = tl.exp2(lse - tl.max(lse, 0))
    value = tl.load(
        Partial + ((b * MAX_PARTS + parts[:, None]) * HQ + head) * D + dims[None, :],
        parts[:, None] < n,
        other=0,
    )
    out = tl.sum(value * weights[:, None], 0) / tl.sum(weights, 0)
    tl.store(Out + (b * HQ + head) * D + dims, out)


@triton.jit
def mark_batch(
    Candidates,
    Flags,
    Lengths,
    CAP: tl.constexpr,
    HQ: tl.constexpr,
    MAX_TILES: tl.constexpr,
    BLOCK: tl.constexpr,
):
    b = tl.program_id(0)
    i = tl.program_id(1) * BLOCK + tl.arange(0, BLOCK)
    n = tl.load(Lengths + b)
    count = HQ * tl.cdiv(n, 128)
    c = tl.load(Candidates + b * HQ * MAX_TILES + i, i < count, other=-1)
    tl.atomic_or(Flags + b * CAP + tl.maximum(c, 0), 1, (i < count) & (c >= 0) & (c < n), sem="relaxed")


@triton.jit
def partition_batch(Order, Flags, Lengths, Result, CAP: tl.constexpr, BLOCK: tl.constexpr):
    b = tl.program_id(0)
    i = tl.arange(0, BLOCK)
    n = tl.load(Lengths + b)
    flag = tl.load(Flags + b * CAP + i, i < n, other=0)
    selected = tl.cumsum(flag, 0)
    total = tl.sum(flag, 0)
    dst = tl.where(flag != 0, selected - 1, total + i - selected)
    page = tl.load(Order + b * CAP + i, i < n, other=0)
    tl.store(Result + b * CAP + dst, page, i < n)
    if n < CAP:
        tl.store(Result + b * CAP + n, b * CAP + n)


class LambdaFA2(PagedFA2):
    """Constant normalized lambda for all ragged rows, without length scaling."""

    def _make_sparse_wrapper(self, decode, collect_stats=False):
        assert decode
        variant = (
            VARIANT.replace("BLASST_IS_DECODE", "true")
            .replace("BLASST_COLLECT_STATS", str(collect_stats).lower())
            .replace("BLASST_EARLY_K", "true")
            .replace("float(p.blasst_a)/kv_len", "float(p.blasst_a)")
        )
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            backend="fa2",
            jit_args=(
                "blasst_batch_lambda_v1_" + ("stats" if collect_stats else "perf"),
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                torch.int32,
                128,
                128,
                ["maybe_blasst_stats"],
                ["uint64_t"],
                ["sm_scale", "blasst_a", "blasst_mma_kv"],
                ["double", "double", "int64_t"],
                "BlasstAttention",
                variant,
            ),
        )


class FA2Batch:
    def __init__(self, workspace, sparse, split=4096):
        self.op = LambdaFA2(sparse, workspace, mma_kv=2) if sparse else PagedFA2(False, workspace)
        if sparse:
            self.op.wrapper = self.op._make_sparse_wrapper(True, False)
            self.op._decode = True
        self.split = split
        self.plan_key = None

    def plan(self, lengths, rows, capacity, hq=32, hk=8):
        key = (tuple(lengths), tuple(rows), capacity)
        if key == self.plan_key:
            return
        b = len(lengths)
        qptr = torch.arange(b + 1, dtype=torch.int32)
        kvptr = torch.tensor([0] + list(np.cumsum(lengths)), dtype=torch.int32)
        indices = torch.from_numpy(
            np.concatenate(
                [
                    np.arange(r * capacity, r * capacity + n, dtype=np.int32)
                    for r, n in zip(rows, lengths)
                ]
            )
        )
        last = torch.ones(b, dtype=torch.int32)
        self.op._plan_args = (qptr, kvptr, indices, last, hq, hk, 128, 1)
        self.op._plan_kwargs = {
            "causal": False,
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
            "fixed_split_size": self.split or None,
            "disable_split_kv": self.split == 0,
        }
        self.op.wrapper.plan(*self.op._plan_args, **self.op._plan_kwargs)
        self.op.stats_wrapper = None
        self.plan_key = key

    def run(self, q, k, v, lam=0.0, stats=None):
        # Batch variant receives normalized lambda directly, so every sequence
        # uses the same threshold despite different KV lengths.
        return self.op.run(q, k, v, a=lam, stats=stats)


class OurBatch:
    def __init__(self, batch, capacity, hq=32, hk=8):
        self.batch, self.capacity, self.hq, self.hk = batch, capacity, hq, hk
        self.max_tiles = triton.cdiv(capacity, 128)
        self.max_parts = triton.cdiv(capacity, 4096)
        self.candidates = torch.empty((batch, hq * self.max_tiles), device="cuda", dtype=torch.int32)
        self.partial = torch.empty((batch, self.max_parts, hq, 128), device="cuda", dtype=torch.float32)
        self.lse = torch.empty((batch, self.max_parts, hq), device="cuda", dtype=torch.float32)
        self.out = torch.empty((batch, hq, 128), device="cuda", dtype=torch.bfloat16)
        self.flags = torch.empty((batch, capacity), device="cuda", dtype=torch.int32)

    @staticmethod
    def metadata(lengths, split):
        counts = [math.ceil(n / split) if split else 1 for n in lengths]
        seq = [b for b, count in enumerate(counts) for _ in range(count)]
        part = [j for count in counts for j in range(count)]
        return tuple(torch.tensor(x, device="cuda", dtype=torch.int32) for x in (counts, seq, part))

    def run(self, q, k, v, order, lengths, meta, split, lam, prefix=4, stats=None, stats_by_row=False):
        counts, seq, part = meta
        loglam = math.log2(min(lam, 0.999999)) if lam > 0 else -float("inf")
        decode_batch[(self.hk, seq.numel())](
            q,
            k,
            v,
            order,
            lengths,
            seq,
            part,
            self.partial,
            self.lse,
            self.candidates,
            stats,
            loglam,
            self.capacity,
            self.hq,
            self.hk,
            q.stride(0),
            q.stride(1),
            self.max_parts,
            self.max_tiles,
            split // 128 if split else 0,
            prefix,
            stats is not None,
            stats_by_row,
            num_warps=4,
        )
        merge_batch[(self.batch, self.hq)](
            self.partial,
            self.lse,
            counts,
            self.out,
            self.hq,
            self.max_parts,
            triton.next_power_of_2(self.max_parts),
        )
        return self.out

    def front(self, order, lengths, result):
        self.flags.zero_()
        mark_batch[(self.batch, triton.cdiv(self.hq * self.max_tiles, 256))](
            self.candidates, self.flags, lengths, self.capacity, self.hq, self.max_tiles, 256
        )
        partition_batch[(self.batch,)](
            order,
            self.flags,
            lengths,
            result,
            self.capacity,
            triton.next_power_of_2(self.capacity),
            num_warps=8,
        )
