"""Retained-tile argmax collection and stable, layer-shared logical KV fronting."""

import flashinfer
import torch
import triton
import triton.language as tl

from fronting.blasst_fa2 import VARIANT, PagedFA2


class OurPagedFA2(PagedFA2):
    def __init__(self, workspace=None, early_k=True):
        super().__init__(True, workspace, mma_kv=2, early_k=early_k)
        self.candidates = None

    def _make_sparse_wrapper(self, decode, collect_stats=False):
        assert decode, "Our method is a decode-only extension"
        variant = VARIANT.replace("BLASST_IS_DECODE", "true")
        variant = variant.replace("BLASST_COLLECT_STATS", str(collect_stats).lower())
        variant = variant.replace("BLASST_EARLY_K", str(self.early_k).lower())
        variant += r"""
struct OurAttention : BlasstAttention {
  int32_t* our_candidates;
  template <typename Params>
  __device__ __host__ OurAttention(const Params& p, uint32_t b, uint8_t* smem)
    : BlasstAttention(p,b,smem) { our_candidates = p.maybe_our_candidates; }
};
"""
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace,
            kv_layout="NHD",
            backend="fa2",
            jit_args=(
                "our_fa2_v1_"
                + ("early_" if self.early_k else "late_")
                + ("stats" if collect_stats else "perf"),
                torch.bfloat16,
                torch.bfloat16,
                torch.bfloat16,
                torch.int32,
                128,
                128,
                ["maybe_blasst_stats", "maybe_our_candidates"],
                ["uint64_t", "int32_t"],
                ["sm_scale", "blasst_a", "blasst_mma_kv"],
                ["double", "double", "int64_t"],
                "OurAttention",
                variant,
            ),
        )

    def plan(self, batch, q_len, kv_len, hq=32, hkv=8, **kwargs):
        assert batch == q_len == 1
        super().plan(batch, q_len, kv_len, hq, hkv, **kwargs)
        shape = (hq, triton.cdiv(kv_len, 128))
        if self.candidates is None or self.candidates.shape != shape:
            self.candidates = torch.empty(shape, device="cuda", dtype=torch.int32)

    def run(self, q, k, v, a=0.0, stats=None, out=None):
        if k.ndim == 3:
            k, v = k.unsqueeze(1), v.unsqueeze(1)
        wrapper = self.wrapper
        if stats is not None:
            if self.stats_wrapper is None:
                self.stats_wrapper = self._make_sparse_wrapper(True, True)
                self.stats_wrapper.plan(*self._plan_args, **self._plan_kwargs)
            wrapper = self.stats_wrapper
            wrapper._paged_kv_indices_buf.copy_(self.wrapper._paged_kv_indices_buf)
        return wrapper.run(q, (k, v), stats, self.candidates, 128**-0.5, float(a), self.mma_kv, out=out)


@triton.jit
def _mark(C, Flags, NC: tl.constexpr, BLOCK: tl.constexpr):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    c = tl.load(C + i, i < NC, other=-1)
    tl.atomic_or(Flags + tl.maximum(c, 0), 1, (i < NC) & (c >= 0), sem="relaxed")


@triton.jit
def _partition(Order, Flags, Result, N: tl.constexpr, BLOCK: tl.constexpr, APPEND: tl.constexpr):
    i = tl.arange(0, BLOCK)
    flag = tl.load(Flags + i, i < N, other=0)
    selected = tl.cumsum(flag, 0)
    total = tl.sum(flag, 0)
    dst = tl.where(flag != 0, selected - 1, total + i - selected)
    page = tl.load(Order + i, i < N, other=0)
    tl.store(Result + dst, page, i < N)
    if APPEND:
        tl.store(Result + N, N)


def front_candidates(order, candidates, flags=None, result=None, append=False):
    """Stable union: selected logical positions first, others in current order."""
    n = order.numel()
    flags = torch.empty(n, device=order.device, dtype=torch.int32) if flags is None else flags
    result = (
        torch.empty(n + int(append), device=order.device, dtype=torch.int32)
        if result is None
        else result
    )
    flags.zero_()
    _mark[(triton.cdiv(candidates.numel(), 256),)](candidates, flags, candidates.numel(), 256)
    _partition[(1,)](order, flags, result, n, triton.next_power_of_2(n), append, num_warps=8)
    return result
