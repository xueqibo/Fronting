"""Independent retained-tile/argmax/permutation checks, including partial tiles."""

import json
from pathlib import Path

import torch

from fronting.blasst_fa2 import PagedFA2, error_metrics
from fronting.our_method import OurPagedFA2, front_candidates

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
records = []
dense = PagedFA2()
for n in (512, 513, 16386):
    torch.manual_seed(n)
    q = (3 * torch.randn(1, 32, 128, device="cuda")).bfloat16()
    k = torch.randn(n, 8, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    op = OurPagedFA2(dense.workspace)
    control = PagedFA2(True, dense.workspace, mma_kv=2)
    for x in (dense, op, control):
        x.plan(1, 1, n, causal=False, disable_split_kv=True)
    stats = torch.zeros(12, device="cuda", dtype=torch.int64)
    baseline = dense.run(q, k, v)
    zero = op.run(q, k, v, stats=stats)
    assert stats[3].item() == 128, stats.tolist()
    assert error_metrics(zero, baseline)["relative_l2"] < 0.006
    for lam in (0.0, 0.2, 0.999999):
        stats.zero_()
        got = op.run(q, k, v, a=n * lam, stats=stats)
        candidates = op.candidates.clone()
        perf = op.run(q, k, v, a=n * lam)
        assert torch.equal(got, perf)
        assert torch.equal(candidates, op.candidates)
        expected_out = control.run(q, k, v, a=n * lam)
        assert torch.equal(got, expected_out), error_metrics(got, expected_out)
        s = torch.einsum("hd,khd->hk", q[0].float(), k.float().repeat_interleave(4, 1))
        maximum = torch.full((32,), -torch.inf, device="cuda")
        expected = torch.full_like(candidates, -1)
        count = 0
        for tile, start in enumerate(range(0, n, 128)):
            score = s[:, start : start + 128]
            val, idx = score.max(-1)
            maximum = maximum.maximum(val)
            keep = (val - maximum) * 128**-0.5 >= (
                float("-inf") if lam == 0 else __import__("math").log(lam)
            )
            keep = keep.reshape(8, 4).any(-1).repeat_interleave(4)
            expected[:, tile] = torch.where(keep, idx + start, -1)
            count += int((~keep.reshape(8, 4).any(-1)).sum())
        # FP32 dot products may differ slightly in accumulation order. Check
        # argmax scores as well as indices to distinguish tied maxima.
        assert torch.equal(candidates >= 0, expected >= 0)
        valid = candidates >= 0
        rows = torch.arange(32, device="cuda")[:, None].expand_as(candidates)
        torch.testing.assert_close(
            s[rows[valid], candidates[valid]], s[rows[valid], expected[valid]], rtol=1e-5, atol=1e-4
        )
        assert stats[0].item() == count
        order = torch.randperm(n, device="cuda", dtype=torch.int32)
        new = front_candidates(order, candidates)
        selected = torch.zeros(n, device="cuda", dtype=torch.bool)
        selected[candidates[valid].long()] = True
        assert torch.equal(new, torch.cat((order[selected], order[~selected])))
        records.append(
            {
                "length": n,
                "lambda": lam,
                "stats": stats.tolist(),
                "candidate_indices_exact": torch.equal(candidates, expected),
                "output_bitwise_matches_blasst": True,
                "stable_permutation": True,
            }
        )
        print(json.dumps(records[-1]), flush=True)
Path("our_method_validation.json").write_text(json.dumps(records, indent=2))
