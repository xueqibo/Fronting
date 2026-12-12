"""Match OurTriton's per-layer core CTA count to the recorded BLASST launch.

Frozen real second-decode traces; this is kernel replay, not a new full-model
logits experiment. Keep BLASST plans/thresholds and Our method's prefix policy.
Recalibrate Our method to 85% after changing splits; retain 16-split control.
"""

import argparse
import json
from pathlib import Path

import numpy as np
import torch
from flashinfer.testing import bench_gpu_time

from fronting.blasst_fa2 import PagedFA2, error_metrics
from fronting.our_method import front_candidates
from fronting.our_triton import OurTriton
from scripts.compare_our_method import calibrate
from scripts.models import ROOT


def time_arm(arm, op, q, k, v, order, a, rate, counts, expected_ctas, layer, args):
    timing = {}
    out = torch.empty_like(q)

    def attention():
        return op.run(q, k, v, a=a, out=out)

    flags = torch.empty(k.shape[0], device="cuda", dtype=torch.int32)
    front = torch.empty(k.shape[0] + 1, device="cuda", dtype=torch.int32)

    def with_front():
        attention()
        front_candidates(order, op.candidates, flags, front, append=True)

    entry = {
        "a": a,
        "actual_skip_rate": rate,
        "stats": counts,
        "expected_core_ctas": expected_ctas if arm != "ours_original" else k.shape[1] * 16,
    }
    paths = [(arm, attention)]
    if arm != "blasst":
        paths.append((arm + "_with_front", with_front))
    for name, run in paths:
        for _ in range(5):
            run()
        if args.profile:
            torch.cuda.synchronize()
            for _ in range(20):
                with torch.cuda.nvtx.range(f"decode2/{name}/layer{layer}"):
                    run()
            torch.cuda.synchronize()
            ms = None
        else:
            samples = bench_gpu_time(run, dry_run_iters=10, repeat_iters=args.repeat)
            ms = float(np.median(samples))
        timing[name] = dict(entry, median_ms=ms)
    return timing


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--layers", type=int, nargs="+", default=list(range(36)))
    parser.add_argument("--repeat", type=int, default=50)
    parser.add_argument("--profile", action="store_true")
    parser.add_argument("--output", required=True)
    parser.add_argument("--our-target", type=float, default=0.85)
    parser.add_argument("--trace-prefix", default="our_decode2")
    parser.add_argument(
        "--no-original", action="store_true", help="Omit the historical 16-split control"
    )
    parser.add_argument(
        "--fixed-trace-thresholds",
        action="store_true",
        help="Replay saved thresholds without calibration",
    )
    parser.add_argument(
        "--use-trace-plans",
        action="store_true",
        help="Match the saved model run instead of the historical launch",
    )
    args = parser.parse_args()
    if not 0 <= args.our_target < 1 or Path(args.trace_prefix).name != args.trace_prefix:
        parser.error("Invalid target or trace prefix")
    if args.trace_prefix != "our_decode2" and not args.no_original:
        parser.error(
            "New traces require --no-original; their saved thresholds are not the historical 16-split control"
        )
    if (args.fixed_trace_thresholds or args.use_trace_plans) and not args.no_original:
        parser.error("Frozen threshold/trace-plan experiments require --no-original")
    torch.set_grad_enabled(False)
    traces = {
        arm: torch.load(f"{args.trace_prefix}_{arm}.pt", weights_only=True) for arm in ("blasst", "ours")
    }
    plans = json.loads((ROOT / "configs/matched_cta.json").read_text())["layers"]
    base = PagedFA2(True, mma_kv=2)
    dense = PagedFA2(False, base.workspace)
    stats = torch.zeros(12, device="cuda", dtype=torch.int64)
    result = {
        "scope": "Frozen real decode-two layer QKV replay; not full-model timing or logits error",
        "matching": "Keep BLASST historical plans, reduce OurTriton splits to match its recorded core CTA count; verify current launches with Nsight",
        "timing": "Warm Nsight kernel medians"
        if args.profile
        else "Cold-L2 CUDA events, 10 warmups, median of 50 samples by default",
        "our_target": None if args.fixed_trace_thresholds else args.our_target,
        "trace_prefix": args.trace_prefix,
        "threshold_scope": "frozen saved thresholds; no search"
        if args.fixed_trace_thresholds
        else "recalibrated outside timing",
        "prefix_policy": "Keep saved per-layer prefix tiles",
        "layers": [],
    }
    if args.profile:
        torch.cuda.profiler.start()
    for layer in args.layers:
        tb, to = (traces[arm][layer] for arm in ("blasst", "ours"))
        hk = tb["k"].shape[1]
        expected_ctas = to["our_splits"] * hk if args.use_trace_plans else plans[layer]["matched_ctas"]
        if not args.use_trace_plans:
            assert tb["split"] == plans[layer]["blasst_split_size"], (layer, tb["split"])
        assert expected_ctas % hk == 0
        splits = expected_ctas // hk
        matched = OurTriton(base.workspace, splits=splits, prefix=to["prefix_tiles"])
        original = OurTriton(base.workspace, splits=16, prefix=to["prefix_tiles"])
        loaded = {}
        validation = {}
        specs = [("blasst", base, tb), ("ours", matched, to)]
        if not args.no_original:
            specs.append(("ours_original", original, to))
        for arm, op, trace in specs:
            q, k, v = (trace[key].cuda() for key in ("q", "k", "v"))
            n, h, hk = k.shape[0], q.shape[1], k.shape[1]
            split_size = tb["split"]
            op.plan(
                1,
                1,
                n,
                h,
                hk,
                causal=False,
                fixed_split_size=split_size or None,
                disable_split_kv=split_size == 0,
            )
            order = (
                trace["order"].cuda()
                if trace["order"] is not None
                else torch.arange(n, device="cuda", dtype=torch.int32)
            )
            op.wrapper._paged_kv_indices_buf.copy_(order)
            if arm == "ours" and not args.fixed_trace_thresholds:
                a, rate, counts = calibrate(op, q, k, v, args.our_target, stats)
                assert abs(rate - args.our_target) < 0.005, (layer, rate, counts)
                if args.trace_prefix != "our_decode2":
                    assert counts == trace["stats"] and splits == trace["our_splits"]
            else:
                a = trace["a"]
                stats.zero_()
                op.run(q, k, v, a=a, stats=stats)
                counts = stats.tolist()
                assert counts == trace["stats"], (layer, arm, counts, trace["stats"])
                rate = counts[0] / counts[1]
            assert counts[3] == 128
            stats.zero_()
            measured = op.run(q, k, v, a=a, stats=stats).clone()
            perf = op.run(q, k, v, a=a)
            assert torch.equal(measured, perf), (layer, arm, "stats/perf mismatch")
            dense.plan(1, 1, n, h, hk, causal=False)
            dense.wrapper._paged_kv_indices_buf.copy_(order)
            reference = dense.run(q, k, v)
            if arm == "ours":
                zero = op.run(q, k, v, a=0.0)
                zero_error = error_metrics(zero, reference)
                assert zero_error["relative_l2"] < 0.006, (layer, zero_error)
                # Restore target-rate candidates after the zero-pruning check.
                op.run(q, k, v, a=a)
                front = front_candidates(order, op.candidates, append=True)
                assert torch.equal(
                    front[:-1].sort().values, torch.arange(n, device="cuda", dtype=torch.int32)
                )
                assert front[-1].item() == n
                validation["matched_zero_pruning_vs_dense"] = zero_error
            validation[arm] = {
                "stats_perf_bitwise_equal": True,
                "attention_error_vs_own_dense_qkv": error_metrics(measured, reference),
            }
            loaded[arm] = (op, q, k, v, order, a, rate, counts)
        timing = {}
        for arm, (op, q, k, v, order, a, rate, counts) in loaded.items():
            timing.update(time_arm(arm, op, q, k, v, order, a, rate, counts, expected_ctas, layer, args))
        row = {
            "layer": layer,
            "kv_length": n,
            "blasst_split_size": tb["split"],
            "matched_splits": splits,
            "matched_ctas": expected_ctas,
            "prefix_tiles": matched.prefix,
            "timing": timing,
            "validation": validation,
        }
        result["layers"].append(row)
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(
            json.dumps(
                {
                    "layer": layer,
                    "ctas": expected_ctas,
                    "timing": {
                        arm: {"ms": val["median_ms"], "rate": val["actual_skip_rate"]}
                        for arm, val in timing.items()
                    },
                }
            ),
            flush=True,
        )
    if args.profile:
        torch.cuda.synchronize()
        torch.cuda.profiler.stop()
    else:
        arms = ["blasst", "ours", "ours_with_front"]
        if not args.no_original:
            arms.extend(("ours_original", "ours_original_with_front"))
        sums = {arm: sum(row["timing"][arm]["median_ms"] for row in result["layers"]) for arm in arms}
        rates = {
            arm: sum(row["timing"][arm]["stats"][0] for row in result["layers"])
            / sum(row["timing"][arm]["stats"][1] for row in result["layers"])
            for arm in arms
            if not arm.endswith("_with_front")
        }
        result["summary"] = {
            "sum_layer_medians_ms": sums,
            "actual_skip_rates": rates,
            "matched_attention_speedup": sums["blasst"] / sums["ours"],
            "matched_with_front_speedup": sums["blasst"] / sums["ours_with_front"],
        }
        if not args.no_original:
            result["summary"]["original_attention_speedup"] = sums["blasst"] / sums["ours_original"]
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(json.dumps(result["summary"]), flush=True)


if __name__ == "__main__":
    main()
