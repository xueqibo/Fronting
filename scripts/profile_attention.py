"""Replay a calibrated workload inside CUDA-profiler/NVTX capture ranges."""

import argparse
import json
from pathlib import Path

import torch

from fronting.blasst_fa2 import PagedFA2

p = argparse.ArgumentParser()
p.add_argument("--results", required=True)
p.add_argument("--phase", choices=["decode", "prefill"], required=True)
p.add_argument("--iterations", type=int, default=10)
args = p.parse_args()
row = next(r for r in json.loads(Path(args.results).read_text()) if r["phase"] == args.phase)
torch.set_grad_enabled(False)
torch.manual_seed(row.get("seed", 42))
b, nq, nk = row["batch"], row["q_len"], row["kv_len"]
q = torch.randn(b * nq, row["hq"], 128, device="cuda", dtype=torch.bfloat16)
k = torch.randn(b * nk, 1, row["hkv"], 128, device="cuda", dtype=torch.bfloat16)
v = torch.randn_like(k)
permutation = torch.randperm(b * nk, device="cuda", dtype=torch.int32)
dense = PagedFA2()
sparse = PagedFA2(True, dense.workspace, mma_kv=row["requested_mma_kv"], early_k=row["early_k"])
for op in (dense, sparse):
    op.plan(
        b,
        nq,
        nk,
        row["hq"],
        row["hkv"],
        causal=args.phase == "prefill",
        fixed_split_size=row["fixed_split_size"] if op.sparse else None,
    )
    op.wrapper._paged_kv_indices_buf.copy_(permutation)
out = torch.empty_like(q)
stats = torch.zeros(12, device="cuda", dtype=torch.int64)
sparse.run(q, k, v, a=row["a"], stats=stats, out=out)
s = stats.tolist()
assert s == row["stats"], (s, row["stats"])
for _ in range(3):
    dense.run(q, k, v, out=out)
    sparse.run(q, k, v, a=0.0, out=out)
    sparse.run(q, k, v, a=row["a"], out=out)
torch.cuda.synchronize()
torch.cuda.profiler.start()
for name, op, threshold in [
    ("original", dense, 0.0),
    ("zero_skip", sparse, 0.0),
    ("blasst_sparse", sparse, row["a"]),
]:
    for _ in range(args.iterations):
        with torch.cuda.nvtx.range(f"{args.phase}/{name}"):
            op.run(q, k, v, a=threshold, out=out)
torch.cuda.synchronize()
torch.cuda.profiler.stop()
print(
    json.dumps(
        {
            "phase": args.phase,
            "iterations_per_arm": args.iterations,
            "actual_block_skip_fraction": s[0] / s[1],
            "profiling_only": "NVTX/CUDA timeline; use benchmark results for cold-L2 timing",
        }
    )
)
