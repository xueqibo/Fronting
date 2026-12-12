"""BF16, page=1 FlashInfer FA2 baseline and BLASST experimental variants."""

import flashinfer
import torch

IMPLEMENTATION = "block_v10"
SPARSITY_DEFINITION = "actual skipped/eligible whole CTA-block iterations; stats[0]/stats[1]"

VARIANT = r"""
#include <flashinfer/attention/variants.cuh>
struct BlasstAttention : flashinfer::DefaultAttention<false, false, false, false> {
  static constexpr bool blasst_decode = BLASST_IS_DECODE;
  static constexpr bool blasst_collect_stats = BLASST_COLLECT_STATS;
  static constexpr bool blasst_early_k = BLASST_EARLY_K;
  uint64_t* blasst_stats;
  float blasst_log2_lambda;
  template <typename Params>
  __device__ __host__ BlasstAttention(const Params& p, uint32_t b, uint8_t* smem)
    : flashinfer::DefaultAttention<false,false,false,false>(p,b,smem) {
    blasst_stats = p.maybe_blasst_stats;
    blasst_log2_lambda = p.blasst_a > 0 ? log2f(fminf(float(p.blasst_a)/kv_len,0.999999f)) : -INFINITY;
  }
};
"""


class PagedFA2:
    def __init__(self, sparse=False, workspace=None, mma_kv=0, early_k=True):
        self.sparse = sparse
        if mma_kv not in (0, 1, 2, 4):
            raise ValueError("mma_kv must be 0 (native), 1, 2, or 4")
        self.mma_kv = mma_kv
        self.early_k = early_k
        self.workspace = (
            workspace
            if workspace is not None
            else torch.zeros(256 << 20, dtype=torch.uint8, device="cuda")
        )
        self.wrapper = None
        self.stats_wrapper = None
        self._decode = None
        if not sparse:
            self.wrapper = flashinfer.BatchPrefillWithPagedKVCacheWrapper(
                self.workspace, kv_layout="NHD", backend="fa2"
            )
        self.key = None

    def _make_sparse_wrapper(self, decode, collect_stats=False):
        variant = VARIANT.replace("BLASST_IS_DECODE", "true" if decode else "false")
        variant = variant.replace("BLASST_COLLECT_STATS", "true" if collect_stats else "false")
        variant = variant.replace("BLASST_EARLY_K", "true" if self.early_k else "false")
        kwargs = {
            "jit_args": (
                "blasst_fa2_bf16_h128_"
                + IMPLEMENTATION
                + ("_early_" if self.early_k else "_late_")
                + ("decode" if decode else "prefill")
                + ("_stats" if collect_stats else "_perf"),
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
            )
        }
        return flashinfer.BatchPrefillWithPagedKVCacheWrapper(
            self.workspace, kv_layout="NHD", backend="fa2", **kwargs
        )

    def plan(
        self,
        batch,
        q_len,
        kv_len,
        hq=32,
        hkv=8,
        causal=True,
        disable_split_kv=False,
        fixed_split_size=None,
    ):
        if self.sparse and self._decode != (q_len == 1):
            self.wrapper = self._make_sparse_wrapper(q_len == 1)
            self._decode = q_len == 1
            self.key = None
        key = (batch, q_len, kv_len, hq, hkv, causal, disable_split_kv, fixed_split_size)
        if self.key == key:
            return
        qptr = torch.arange(batch + 1, dtype=torch.int32) * q_len
        kvptr = torch.arange(batch + 1, dtype=torch.int32) * kv_len
        indices = torch.arange(batch * kv_len, dtype=torch.int32)
        last = torch.ones(batch, dtype=torch.int32)
        self._plan_args = (qptr, kvptr, indices, last, hq, hkv, 128, 1)
        self._plan_kwargs = {
            "causal": causal,
            "q_data_type": torch.bfloat16,
            "kv_data_type": torch.bfloat16,
            "disable_split_kv": disable_split_kv,
            "fixed_split_size": fixed_split_size,
        }
        self.wrapper.plan(*self._plan_args, **self._plan_kwargs)
        self.stats_wrapper = None
        self.key = key

    def run(self, q, k, v, a=0.0, stats=None, out=None):
        assert q.dtype == k.dtype == v.dtype == torch.bfloat16
        if k.ndim == 3:
            k, v = k.unsqueeze(1), v.unsqueeze(1)
        if self.sparse:
            wrapper = self.wrapper
            if stats is not None:
                if self.stats_wrapper is None:
                    self.stats_wrapper = self._make_sparse_wrapper(self._decode, collect_stats=True)
                    self.stats_wrapper.plan(*self._plan_args, **self._plan_kwargs)
                wrapper = self.stats_wrapper
                # Benchmarks can permute physical pages after plan(). Both
                # builds must see the exact same cache, including that mapping.
                wrapper._paged_kv_indices_buf.copy_(self.wrapper._paged_kv_indices_buf)
            return wrapper.run(q, (k, v), stats, 128**-0.5, float(a), self.mma_kv, out=out)
        return self.wrapper.run(q, (k, v), out=out)


def error_metrics(out, ref):
    delta = out.float() - ref.float()
    rows = delta.norm(dim=-1) / ref.float().norm(dim=-1).clamp_min(1e-8)
    return {
        "relative_l2": (delta.norm() / ref.float().norm().clamp_min(1e-8)).item(),
        "max_abs": delta.abs().max().item(),
        "p99_row_relative_l2": torch.quantile(rows.flatten(), 0.99).item(),
        "max_row_relative_l2": rows.max().item(),
    }
