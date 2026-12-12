"""BLASST AE input shapes and timing method, with the requested FA2/page=1 baseline."""

import argparse
import gc
import hashlib
import json
import math

import numpy as np
import torch
from flashinfer.testing import bench_gpu_time

from fronting.blasst_fa2 import IMPLEMENTATION, SPARSITY_DEFINITION, PagedFA2
from scripts.models import HEADER


def error_metrics_chunked(out, ref, chunk_rows=65536):
    """Avoid full-size FP32 copies and compute P99 on the CPU for large batches."""
    actual = out.reshape(-1, out.shape[-1])
    expected = ref.reshape_as(actual)
    row_errors = np.empty(actual.shape[0], dtype=np.float32)
    sum_delta_sq, sum_ref_sq, max_abs = 0.0, 0.0, 0.0
    for start in range(0, actual.shape[0], chunk_rows):
        stop = min(start + chunk_rows, actual.shape[0])
        r = expected[start:stop].float()
        delta = actual[start:stop].float() - r
        sum_delta_sq += delta.square().sum().item()
        sum_ref_sq += r.square().sum().item()
        max_abs = max(max_abs, delta.abs().max().item())
        row_errors[start:stop] = (delta.norm(dim=-1) / r.norm(dim=-1).clamp_min(1e-8)).cpu().numpy()
    return {
        "relative_l2": math.sqrt(sum_delta_sq / max(sum_ref_sq, 1e-16)),
        "max_abs": max_abs,
        "p99_row_relative_l2": float(np.quantile(row_errors, 0.99)),
        "max_row_relative_l2": float(row_errors.max()),
    }


p = argparse.ArgumentParser()
p.add_argument("--phase", choices=["all", "decode", "prefill"], default="all")
p.add_argument("--batch-size", type=int)
p.add_argument("--decode-batch-size", type=int)
p.add_argument("--prefill-batch-size", type=int)
p.add_argument("--prefill-lengths", type=int, nargs="+", default=[65536])
p.add_argument("--decode-lengths", type=int, nargs="+", default=[16384])
p.add_argument("--output")
p.add_argument("--target-sparsity", type=float, default=0.5)
p.add_argument("--late-k", action="store_true")
p.add_argument("--warmup-iters", type=int, default=10)
p.add_argument("--repeat-iters", type=int, default=50)
p.add_argument("--decode-mma-kv", type=int, choices=[0, 1, 2], default=0)
p.add_argument("--prefill-mma-kv", type=int, choices=[0, 1, 2, 4], default=0)
args = p.parse_args()
if not 0 < args.target_sparsity < 1:
    p.error("target sparsity must lie strictly between zero and one")
target = args.target_sparsity
for batch_arg in (args.batch_size, args.decode_batch_size, args.prefill_batch_size):
    if batch_arg is not None and batch_arg < 1:
        p.error("batch size must be positive")
torch.set_grad_enabled(False)
torch.manual_seed(42)
configs = [
    ("decode", args.decode_batch_size or args.batch_size or 128, 1, n) for n in args.decode_lengths
]
configs += [
    ("prefill", args.prefill_batch_size or args.batch_size or 1, n, n) for n in args.prefill_lengths
]
results = []


def benchmark(phase, b, nq, nk):
    q_bytes = b * nq * 64 * 128 * 2
    kv_bytes = b * nk * 4 * 128 * 2 * 2
    estimated_peak = 3 * q_bytes + kv_bytes + (768 << 20)
    free, _ = torch.cuda.mem_get_info()
    if estimated_peak > free:
        raise RuntimeError(
            f"{phase} B={b}, Q={nq}, KV={nk}: estimated {estimated_peak / 2**30:.1f} GiB exceeds free {free / 2**30:.1f} GiB"
        )
    torch.cuda.reset_peak_memory_stats()
    print(
        json.dumps(
            {
                "phase": phase,
                "batch": b,
                "q_len": nq,
                "kv_len": nk,
                "estimated_peak_gib": estimated_peak / 2**30,
            }
        ),
        flush=True,
    )
    torch.manual_seed(42)
    q = torch.randn(b * nq, 64, 128, device="cuda", dtype=torch.bfloat16)
    k = torch.randn(b * nk, 1, 4, 128, device="cuda", dtype=torch.bfloat16)
    v = torch.randn_like(k)
    permutation = torch.randperm(b * nk, device="cuda", dtype=torch.int32)
    dense = PagedFA2()
    matched = PagedFA2(False, dense.workspace)
    mma_kv = args.decode_mma_kv if phase == "decode" else args.prefill_mma_kv
    sparse = PagedFA2(True, dense.workspace, mma_kv=mma_kv, early_k=not args.late_k)
    split = None
    for op, size in [(dense, None), (matched, split), (sparse, split)]:
        op.plan(b, nq, nk, 64, 4, causal=phase == "prefill", fixed_split_size=size)
        op.wrapper._paged_kv_indices_buf.copy_(permutation)
    stats = torch.zeros(12, device="cuda", dtype=torch.int64)

    def fraction(a):
        stats.zero_()
        sparse.run(q, k, v, a=a, stats=stats)
        s = stats.tolist()
        return s[0] / max(s[1], 1), s

    reachable, _ = fraction(nk * 0.999999)
    if reachable < target - 0.002:
        raise ValueError(f"{phase} requested skip rate {target} exceeds measured maximum {reachable}")
    lo, hi = -16.0, math.log2(nk * 0.999999)
    best = None
    for iteration in range(24):
        a = 2 ** ((lo + hi) / 2)
        frac, s = fraction(a)
        print(
            json.dumps(
                {
                    "phase": phase,
                    "kv_len": nk,
                    "calibration_iteration": iteration,
                    "a": a,
                    "sparsity": frac,
                }
            ),
            flush=True,
        )
        if best is None or abs(frac - target) < abs(best[1] - target):
            best = (a, frac, s)
        if frac < target:
            lo = math.log2(a)
        else:
            hi = math.log2(a)
        if abs(frac - target) < 0.002:
            break
    a, frac, s = best
    assert abs(frac - target) < 0.0025, (target, frac)
    od = torch.empty_like(q)
    os = torch.empty_like(q)
    matched.run(q, k, v, out=od)
    sparse.run(q, k, v, a=0.0, out=os)
    zero_equal = torch.equal(os, od)
    zero_error = error_metrics_chunked(os, od)
    if not mma_kv:
        assert zero_equal, "Zero-skip output differs from native FA2"
    else:
        assert zero_error["relative_l2"] < 0.006, zero_error
    dense.run(q, k, v, out=od)
    sparse.run(q, k, v, a=a, out=os)
    error = error_metrics_chunked(os, od)
    stats.zero_()
    sparse.run(q, k, v, a=a, stats=stats, out=od)
    assert torch.equal(os, od), "Statistics and timed kernels produce different outputs"
    assert stats.tolist() == s, "Calibrated skip counters changed on replay"
    del od
    torch.cuda.empty_cache()
    timing = {}
    for name, op, threshold in [
        ("original_default", dense, 0.0),
        ("original_matched_plan", matched, 0.0),
        ("modified_zero_skip", sparse, 0.0),
        ("blasst_sparse", sparse, a),
    ]:
        samples = bench_gpu_time(
            lambda op=op, threshold=threshold: op.run(q, k, v, a=threshold, out=os),
            dry_run_iters=args.warmup_iters,
            repeat_iters=args.repeat_iters,
        )
        timing[name] = {
            "median_ms": float(np.median(samples)),
            "p10_ms": float(np.percentile(samples, 10)),
            "p90_ms": float(np.percentile(samples, 90)),
        }
    row = {
        "phase": phase,
        "batch": b,
        "q_len": nq,
        "kv_len": nk,
        "hq": 64,
        "hkv": 4,
        "head_dim": 128,
        "dtype": "bf16",
        "page_size": 1,
        "a": a,
        "actual_sparsity": frac,
        "stats": s,
        "fixed_split_size": split,
        "timing": timing,
        "whole_cta_skip_fraction": s[0] / max(s[1], 1),
        "whole_block_skip_fraction": s[0] / max(s[1], 1),
        "pv_warp_skip_fraction": s[8] / max(s[9], 1),
        "row_skip_vote_fraction": s[6] / max(s[7], 1),
        "sparsity_definition": SPARSITY_DEFINITION,
        "implementation": IMPLEMENTATION,
        "target_sparsity": target,
        "early_k": not args.late_k,
        "seed": 42,
        "coordination_scope": "whole CTA; row maximum and pruning running maximum shared across KV warps",
        "requested_mma_kv": mma_kv,
        "v_block_skip_fraction": s[10] / max(s[11], 1) if s[11] else 0.0,
        "speedup_vs_original_default": timing["original_default"]["median_ms"]
        / timing["blasst_sparse"]["median_ms"],
        "speedup_vs_matched_plan": timing["original_matched_plan"]["median_ms"]
        / timing["blasst_sparse"]["median_ms"],
        "error_vs_original": error,
        "zero_skip_bitwise_matches_matched_baseline": zero_equal,
        "zero_skip_error_vs_matched_baseline": zero_error,
        "stats_and_perf_outputs_bitwise_equal": True,
        "patched_header_sha256": hashlib.sha256(HEADER.read_bytes()).hexdigest(),
        "peak_allocated_gib": torch.cuda.max_memory_allocated() / 2**30,
        "timing_method": f"FlashInfer bench_gpu_time, dry_run_iters={args.warmup_iters}, repeat_iters={args.repeat_iters}, median; default cold-L2 CUDA events, as AE",
    }
    return row


for phase, b, nq, nk in configs:
    if args.phase not in ("all", phase):
        continue
    row = benchmark(phase, b, nq, nk)
    results.append(row)
    print(json.dumps(row), flush=True)
    with open(args.output or f"kernel_{args.phase}.json", "w") as output:
        json.dump(results, output, indent=2)
    gc.collect()
    torch.cuda.empty_cache()
