"""Independent FP32 ragged-batch reference, page permutation and front checks."""

import argparse
import json
import math
from pathlib import Path

import torch

from fronting.batch_decode import FA2Batch, OurBatch
from fronting.blasst_fa2 import PagedFA2, error_metrics


def reference(q, k, v, order, lam, split, prefix):
    n = order.numel()
    hk, d = k.shape[1:]
    hq, group = q.shape[0], q.shape[0] // hk
    k, v = (
        k[order.long()].float().repeat_interleave(group, 1),
        v[order.long()].float().repeat_interleave(group, 1),
    )
    scores = torch.einsum("hd,khd->hk", q.float(), k) / math.sqrt(d)
    nt = math.ceil(n / 128)
    per = split // 128 if split else nt
    parts = math.ceil(n / split) if split else 1
    candidates = torch.full((hq, nt), -1, device="cuda", dtype=torch.int32)
    states, skipped = [], 0
    for part in range(parts):
        pm, m = [torch.full((hq,), -torch.inf, device="cuda") for _ in range(2)]
        den, acc = torch.zeros(hq, device="cuda"), torch.zeros((hq, d), device="cuda")
        schedule = list(range(min(prefix, nt))) + list(
            range(max(prefix, part * per), min((part + 1) * per, nt))
        )
        for tile in schedule:
            start, stop = tile * 128, min(n, (tile + 1) * 128)
            s = scores[:, start:stop]
            local, idx = s.max(-1)
            pm = pm.maximum(local)
            if tile < prefix and part != 0:
                continue
            keep = (local - pm >= (math.log(lam) if lam > 0 else -math.inf)).reshape(hk, group).any(-1)
            skipped += int((~keep).sum())
            keep = keep.repeat_interleave(group)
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
    for a, z, m in states:
        w = torch.exp(m - maximum)
        num += a * w[:, None]
        den += z * w
    return num / den[:, None], candidates, skipped, nt * hk


parser = argparse.ArgumentParser()
parser.add_argument("--output", default="batch_decode_validation.json")
args = parser.parse_args()
torch.set_grad_enabled(False)
torch.backends.cuda.matmul.allow_tf32 = False
torch.manual_seed(1217)
records = []
for lengths, split in (([257, 513, 769, 1025, 511, 128, 129, 777], 0), ([8193, 12345], 4096)):
    b = len(lengths)
    cap = 16384 if split else 2048
    hq, hk, d = 32, 8, 128
    q = (3 * torch.randn(b, hq, d, device="cuda")).bfloat16()
    k = torch.randn(b * cap, hk, d, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    order = torch.empty((b, cap), device="cuda", dtype=torch.int32)
    for row, n in enumerate(lengths):
        order[row, :n] = torch.randperm(n, device="cuda", dtype=torch.int32) + row * cap
    ns = torch.tensor(lengths, device="cuda", dtype=torch.int32)
    op = OurBatch(b, cap)
    meta = op.metadata(lengths, split)
    for prefix in (0, 4):
        for lam in (0.0, 0.2, 0.8):
            stats = torch.zeros(2, device="cuda", dtype=torch.int64)
            got = op.run(q, k, v, order, ns, meta, split, lam, prefix, stats).clone()
            assert torch.equal(got, op.run(q, k, v, order, ns, meta, split, lam, prefix))
            expected = []
            skips = eligible = 0
            per_row_counts = []
            for row, n in enumerate(lengths):
                ref, c, s, t = reference(q[row], k, v, order[row, :n], lam, split, prefix)
                expected.append(ref)
                skips += s
                eligible += t
                per_row_counts.append([s, t])
                actual = op.candidates[row, : hq * math.ceil(n / 128)].reshape(hq, -1)
                assert torch.equal(actual, c), (row, n, split, prefix, lam, "candidates")
            error = error_metrics(got, torch.stack(expected))
            assert error["relative_l2"] < 0.006, error
            assert stats.tolist() == [skips, eligible], (stats.tolist(), skips, eligible)
            row_stats = torch.zeros((b, 2), device="cuda", dtype=torch.int64)
            row_output = op.run(
                q, k, v, order, ns, meta, split, lam, prefix, row_stats, stats_by_row=True
            )
            assert torch.equal(got, row_output)
            assert row_stats.tolist() == per_row_counts, (row_stats.tolist(), per_row_counts)
            front = torch.empty_like(order)
            op.front(order, ns, front)
            for row, n in enumerate(lengths):
                c = op.candidates[row, : hq * math.ceil(n / 128)]
                selected = torch.zeros(n, device="cuda", dtype=torch.bool)
                selected[c[c >= 0].long()] = True
                assert torch.equal(
                    front[row, :n], torch.cat((order[row, :n][selected], order[row, :n][~selected]))
                )
                assert front[row, n].item() == row * cap + n
            records.append(
                {
                    "lengths": lengths,
                    "split": split,
                    "prefix": prefix,
                    "lambda": lam,
                    "error": error,
                    "stats_perf_equal": True,
                    "candidates_exact": True,
                    "counts_exact": True,
                    "front_exact": True,
                }
            )
            print(json.dumps(records[-1]), flush=True)
    workspace = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    batched = FA2Batch(workspace, True, split)
    batched.plan(lengths, list(range(b)), cap)
    for lam in (0.0, 0.4):
        stats = torch.zeros(12, device="cuda", dtype=torch.int64)
        got = batched.run(q, k, v, lam, stats)
        expected = []
        counts = [0, 0]
        for row, n in enumerate(lengths):
            single = PagedFA2(True, workspace, mma_kv=2)
            single.plan(
                1, 1, n, causal=False, fixed_split_size=split or None, disable_split_kv=split == 0
            )
            s = torch.zeros(12, device="cuda", dtype=torch.int64)
            expected.append(
                single.run(
                    q[row : row + 1],
                    k[row * cap : row * cap + n],
                    v[row * cap : row * cap + n],
                    a=lam * n,
                    stats=s,
                )[0]
            )
            counts[0] += s[0].item()
            counts[1] += s[1].item()
        assert error_metrics(got, torch.stack(expected))["relative_l2"] < 0.006
        assert stats[:2].tolist() == counts
        records.append(
            {"FA2_batch_vs_single": True, "lengths": lengths, "lambda": lam, "counts": counts}
        )
    del q, k, v, op, batched, workspace
    torch.cuda.empty_cache()
Path(args.output).write_text(json.dumps(records, indent=2))
print("Ragged batch decode validation passed", flush=True)
