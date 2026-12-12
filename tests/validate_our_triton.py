"""FP32 reference for whole-tile prefix-seeded split decode, independent of Triton."""

import json
import math
from pathlib import Path

import torch

from fronting.blasst_fa2 import PagedFA2, error_metrics
from fronting.our_method import front_candidates
from fronting.our_triton import OurTriton

torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False


def reference(q, k, v, order, lam, splits, prefix):
    n, hk, d = k.shape
    hq, group = q.shape[1], q.shape[1] // hk
    k, v = (
        k[order.long()].float().repeat_interleave(group, 1),
        v[order.long()].float().repeat_interleave(group, 1),
    )
    score = torch.einsum("hd,khd->hk", q[0].float(), k) * (d**-0.5)
    nt, per = (n + 127) // 128, math.ceil(math.ceil(n / 128) / splits)
    candidates = torch.full((hq, nt), -1, device="cuda", dtype=torch.int32)
    states, skipped = [], 0
    for part in range(splits):
        pm, m = [torch.full((hq,), -torch.inf, device="cuda") for _ in range(2)]
        den, acc = torch.zeros(hq, device="cuda"), torch.zeros((hq, d), device="cuda")
        schedule = list(range(min(prefix, nt))) + list(
            range(max(prefix, part * per), min((part + 1) * per, nt))
        )
        for tile in schedule:
            start, stop = tile * 128, min(n, (tile + 1) * 128)
            s = score[:, start:stop]
            local, idx = s.max(-1)
            pm = pm.maximum(local)
            if tile < prefix and part != 0:
                continue
            keep = local - pm >= (math.log(lam) if lam > 0 else -torch.inf)
            keep = keep.reshape(hk, group).any(-1).repeat_interleave(group)
            skipped += int((~keep.reshape(hk, group).any(-1)).sum())
            candidates[:, tile] = torch.where(keep, idx + start, -1)
            next_m = torch.where(keep, m.maximum(local), m)
            shift = torch.where(keep, next_m, 0.0)
            scale = torch.where(keep, torch.exp(m - shift), 1.0)
            p = torch.where(keep[:, None], torch.exp(s - shift[:, None]), 0.0).bfloat16().float()
            acc = acc * scale[:, None] + torch.einsum("hk,khd->hd", p, v[start:stop])
            den = den * scale + p.sum(-1)
            m = next_m
        states.append((acc, den, m))
    maximum = torch.stack([x[2] for x in states]).max(0).values
    num, den = torch.zeros_like(states[0][0]), torch.zeros(hq, device="cuda")
    for acc, z, m in states:
        scale = torch.exp(m - maximum)
        num += acc * scale[:, None]
        den += z * scale
    return (num / den[:, None]).unsqueeze(0), candidates, (skipped, nt * hk)


records = []
for n in (512, 513, 16386):
    torch.manual_seed(n)
    q = (3 * torch.randn(1, 32, 128, device="cuda")).bfloat16()
    k = torch.randn(n, 8, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    order = torch.randperm(n, device="cuda", dtype=torch.int32)
    for splits, prefix in ((1, 0), (8, 4), (16, 4)):
        op = OurTriton(splits=splits, prefix=prefix)
        op.plan(1, 1, n)
        op.wrapper._paged_kv_indices_buf.copy_(order)
        for lam in (0.0, 0.2, 0.999999):
            stats = torch.zeros(12, device="cuda", dtype=torch.int64)
            got = op.run(q, k, v, a=n * lam, stats=stats)
            c = op.candidates.clone()
            perf = op.run(q, k, v, a=n * lam)
            assert torch.equal(got, perf) and torch.equal(c, op.candidates)
            expected, candidates, counts = reference(q, k, v, order, lam, splits, prefix)
            assert tuple(stats[:2].tolist()) == counts, (stats.tolist(), counts)
            assert torch.equal(c, candidates), (n, splits, lam, (c != candidates).sum().item())
            error = error_metrics(got, expected)
            assert error["relative_l2"] < 0.006, error
            if lam == 0:
                dense = PagedFA2()
                dense.plan(1, 1, n, causal=False, disable_split_kv=True)
                dense.wrapper._paged_kv_indices_buf.copy_(order)
                assert error_metrics(got, dense.run(q, k, v))["relative_l2"] < 0.006
            selected = torch.zeros(n, device="cuda", dtype=torch.bool)
            selected[c[c >= 0].long()] = True
            assert torch.equal(
                front_candidates(order, c), torch.cat((order[selected], order[~selected]))
            )
            row = {
                "length": n,
                "splits": splits,
                "prefix_tiles": prefix,
                "lambda": lam,
                "counts": counts,
                "candidates_exact": True,
                "stats_perf_bitwise_equal": True,
                "error_vs_reference": error,
            }
            records.append(row)
            print(json.dumps(row), flush=True)
            Path("our_triton_validation.json").write_text(json.dumps(records, indent=2))
