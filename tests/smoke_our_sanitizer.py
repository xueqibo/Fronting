"""Small kernel-only workload for Compute Sanitizer, avoiding model loading."""

import torch

from fronting.blasst_fa2 import PagedFA2, error_metrics
from fronting.our_method import OurPagedFA2, front_candidates
from fronting.our_triton import OurTriton

torch.set_grad_enabled(False)
torch.manual_seed(42)
n = 513
q = (3 * torch.randn(1, 32, 128, device="cuda")).bfloat16()
k = torch.randn(n, 8, 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)
dense = PagedFA2()
dense.plan(1, 1, n, causal=False, disable_split_kv=True)
reference = dense.run(q, k, v)
for op in (OurPagedFA2(dense.workspace), OurTriton(splits=16, prefix=4)):
    op.plan(1, 1, n, causal=False, disable_split_kv=True)
    for a in (0.0, n * 0.8):
        stats = torch.zeros(12, device="cuda", dtype=torch.int64)
        counted = op.run(q, k, v, a=a, stats=stats)
        perf = op.run(q, k, v, a=a)
        assert torch.equal(counted, perf) and torch.isfinite(perf).all()
        if a == 0:
            assert error_metrics(perf, reference)["relative_l2"] < 0.006
        new_order = front_candidates(op.wrapper._paged_kv_indices_buf, op.candidates)
        assert torch.equal(new_order.sort().values, torch.arange(n, device="cuda", dtype=torch.int32))
        appended = front_candidates(op.wrapper._paged_kv_indices_buf, op.candidates, append=True)
        assert torch.equal(appended[:-1], new_order) and appended[-1].item() == n
torch.cuda.synchronize()
print("Kernel and stable-fronting sanitizer workload passed")
