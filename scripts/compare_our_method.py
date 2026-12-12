"""Shared real-text prefill, two teacher-forced decodes; report decode two only.

Threshold search is per layer/step on this input, outside timing. This is an
operating-point experiment, not held-out model-quality evaluation.
"""

import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import numpy as np
import torch

from fronting.blasst_fa2 import PagedFA2, error_metrics
from fronting.our_method import OurPagedFA2, front_candidates
from fronting.our_triton import OurTriton
from scripts.models import HEADER, ROOT, load_model


def calibrate(op, q, k, v, target, stats, tolerance=0.002):
    n = k.shape[0]

    def measure(a):
        stats.zero_()
        op.run(q, k, v, a=a, stats=stats)
        s = stats.tolist()
        return s[0] / max(s[1], 1), s

    rate, counts = measure(n * 0.999999)
    best = (n * 0.999999, rate, counts)
    if rate < target - tolerance:
        return best
    low, high = -18.0, math.log2(n * 0.999999)
    for _ in range(27):
        mid = (low + high) / 2
        a = 2**mid
        rate, counts = measure(a)
        if abs(rate - target) < abs(best[1] - target):
            best = (a, rate, counts)
        if abs(rate - target) < tolerance:
            break
        if rate < target:
            low = mid
        else:
            high = mid
    return best


class ExperimentAdapter:
    def __init__(
        self, prefill_target=0.75, split=4096, our_target=0.85, matched_plans=None, fixed_params=None
    ):
        self.dense = PagedFA2()
        self.blasst = PagedFA2(True, self.dense.workspace, mma_kv=2)
        self.prefill = PagedFA2(True, self.dense.workspace)
        self.ours_first = OurPagedFA2(self.dense.workspace)
        self.ours = OurTriton(self.dense.workspace, splits=16, prefix=4)
        self.stats = torch.zeros(12, device="cuda", dtype=torch.int64)
        self.prefill_target, self.split = prefill_target, split
        self.our_target = our_target
        self.matched_plans = matched_plans or {}
        self.fixed_params = fixed_params
        self.mode, self.step = "prefill", 0
        self.search, self.capture = True, False
        self.thresholds, self.counts, self.orders, self.plans = {}, {}, {}, {}
        self.traces = []
        self.replay_expected = {}
        self.debug_replay = False
        self.layer_ops = {}
        self.front_buffers = {}

    def __call__(self, module, query, key, value, attention_mask, scaling=None, **kwargs):
        b, h, nq, d = query.shape
        assert b == 1 and d == 128
        q = query[0].transpose(0, 1)
        k, v = key[0].transpose(0, 1), value[0].transpose(0, 1)
        n, hk = k.shape[:2]
        layer = module.layer_idx
        tag = (self.mode, self.step, layer)
        if nq > 1:
            op, target = self.prefill, self.prefill_target
        elif self.mode == "dense":
            op, target = self.dense, 0.0
        else:
            op = (
                (self.ours_first if self.step == 1 else self.ours)
                if self.mode == "ours"
                else self.blasst
            )
            target = self.our_target if self.mode == "ours" and self.step == 2 else 0.75
        is_our = nq == 1 and self.mode == "ours" and self.step == 2
        is_front = nq == 1 and self.mode == "ours"
        phase = "prefill" if nq > 1 else ("first" if self.step == 1 else self.mode)
        fixed = self.fixed_params[phase][layer] if self.fixed_params and op.sparse else None
        if nq == 1:
            # A wrapper owns asynchronous planner metadata. Replanning one
            # shared wrapper across layers with different splits can overwrite
            # pinned staging buffers before the prior plan's copy completes.
            # Keep one plan per layer and step; the float workspace is reusable
            # because all kernels run in order on the same CUDA stream.
            if tag not in self.layer_ops:
                if is_our:
                    parts = self.matched_plans[layer]["matched_splits"] if self.matched_plans else 16
                    if fixed is not None:
                        parts = fixed["splits"]
                    self.layer_ops[tag] = OurTriton(self.dense.workspace, splits=parts, prefix=4)
                elif is_front:
                    self.layer_ops[tag] = OurPagedFA2(self.dense.workspace)
                else:
                    self.layer_ops[tag] = PagedFA2(
                        self.mode != "dense",
                        self.dense.workspace,
                        mma_kv=2 if self.mode != "dense" else 0,
                    )
            op = self.layer_ops[tag]
        initial_split, initial_prefix = self.split if nq == 1 else None, 4
        if self.matched_plans and nq == 1 and self.step == 2 and self.mode in ("blasst", "ours"):
            initial_split = self.matched_plans[layer]["blasst_split_size"]
            initial_prefix = self.matched_plans[layer]["prefix_tiles"]
        if fixed is not None:
            initial_split = fixed.get("split_size")
            initial_prefix = fixed.get("prefix_tiles", 0)
        split, prefix = self.plans.get(tag, (initial_split, initial_prefix))
        if is_our:
            op.prefix = prefix
        op.plan(
            1,
            nq,
            n,
            h,
            hk,
            causal=nq > 1,
            fixed_split_size=split or None,
            disable_split_kv=nq == 1 and split == 0,
        )
        order = None
        if is_front:
            if self.step == 1:
                order = torch.arange(n, device="cuda", dtype=torch.int32)
            else:
                order = self.orders[layer]
            # Decode one's fronting already constructs decode two's full page
            # order including its newly appended page. A stable per-layer plan
            # keeps that order, so replay needs no repeated host-to-GPU copy.
            if self.search:
                op.wrapper._paged_kv_indices_buf.copy_(order)
        if fixed is not None:
            self.thresholds[tag] = fixed["lambda"] * n
            self.plans[tag] = (split, op.prefix if is_our else 0)
            if self.search:
                self.stats.zero_()
                op.run(q, k, v, a=self.thresholds[tag], stats=self.stats)
                self.counts[tag] = self.stats.tolist()
        elif op.sparse and self.search:
            a, rate, counts = calibrate(op, q, k, v, target, self.stats)
            if nq == 1 and not is_our:
                for candidate_split in (8192, 16384, 0):
                    if rate >= target - 0.002:
                        break
                    split = candidate_split
                    op.plan(
                        1,
                        nq,
                        n,
                        h,
                        hk,
                        causal=False,
                        fixed_split_size=split or None,
                        disable_split_kv=split == 0,
                    )
                    if order is not None:
                        op.wrapper._paged_kv_indices_buf.copy_(order)
                    a, rate, counts = calibrate(op, q, k, v, target, self.stats)
            elif is_our and not self.matched_plans:
                for prefix in (8, 16, 32):
                    if rate >= target - 0.002:
                        break
                    op.prefix = prefix
                    a, rate, counts = calibrate(op, q, k, v, target, self.stats)
            self.plans[tag] = (split, op.prefix if is_our else 0)
            if nq == 1:
                # BF16 score ties can make several tile decisions change at
                # one threshold. Record the attained rate without faking a
                # fractional tile; a half percentage point is the limit.
                assert abs(rate - target) < 0.005, (tag, rate, target)
            self.thresholds[tag] = a
            self.counts[tag] = counts
            print(
                json.dumps(
                    {
                        "mode": self.mode,
                        "step": self.step,
                        "layer": layer,
                        "target": target,
                        "actual": rate,
                        "a": a,
                        "split": split,
                        "prefix_tiles": op.prefix if is_our else 0,
                    }
                ),
                flush=True,
            )
        a = self.thresholds.get(tag, 0.0)
        with torch.cuda.nvtx.range(f"model/{self.mode}/decode{self.step}/layer{layer}"):
            out = op.run(q, k, v, a=a)
            if is_front:
                if tag not in self.front_buffers:
                    self.front_buffers[tag] = (
                        torch.empty(n, device="cuda", dtype=torch.int32),
                        torch.empty(n + 1, device="cuda", dtype=torch.int32),
                    )
                flags, result = self.front_buffers[tag]
                new_order = front_candidates(order, op.candidates, flags, result, append=True)
                if self.step == 1:
                    self.orders[layer] = new_order
        if self.capture and nq == 1:
            self.replay_expected[layer] = (q.cpu(), k[-1].cpu(), out.cpu())
            self.traces.append(
                {
                    "layer": layer,
                    "q": q.cpu(),
                    "k": k.cpu(),
                    "v": v.cpu(),
                    "order": order.cpu() if order is not None else None,
                    "a": a,
                    "stats": self.counts.get(tag),
                    "split": split,
                    "our_splits": op.splits if is_our else None,
                    "prefix_tiles": op.prefix if is_our else 0,
                }
            )
        if self.debug_replay and layer in self.replay_expected:
            eq, ek, eo = self.replay_expected[layer]
            qe, ke, oe = (
                torch.equal(q.cpu(), eq),
                torch.equal(k[-1].cpu(), ek),
                torch.equal(out.cpu(), eo),
            )
            if not (qe and ke and oe):
                print(
                    json.dumps(
                        {
                            "debug_layer": layer,
                            "q_equal": qe,
                            "new_k_equal": ke,
                            "output_equal": oe,
                            "out_error": error_metrics(out.cpu(), eo),
                            "selected_plan": self.plans.get(tag),
                            "active_plan": getattr(op, "key", None),
                        }
                    ),
                    flush=True,
                )
        return out.unsqueeze(0), None


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--length", type=int, default=16384)
    parser.add_argument("--split", type=int, default=4096)
    parser.add_argument("--warmup", type=int, default=5)
    parser.add_argument("--repeat", type=int, default=20)
    parser.add_argument("--output", default="our_method_model.json")
    parser.add_argument("--our-target", type=float, default=0.85)
    parser.add_argument(
        "--matched-cta-config", help="Existing matched-CTA JSON containing per-layer plans"
    )
    parser.add_argument("--trace-prefix", default="our_decode2")
    parser.add_argument(
        "--fixed-thresholds", help="Frozen per-phase/per-layer lambda config; disables threshold search"
    )
    args = parser.parse_args()
    if not 0 <= args.our_target < 1:
        parser.error("--our-target must be in [0, 1)")
    if Path(args.trace_prefix).name != args.trace_prefix:
        parser.error("--trace-prefix must be a filename prefix, not a path")
    if (args.our_target != 0.85 or args.matched_cta_config or args.fixed_thresholds) and (
        args.output == "our_method_model.json" or args.trace_prefix == "our_decode2"
    ):
        parser.error("New operating points require a new --output and --trace-prefix")
    matched_plans = None
    if args.matched_cta_config:
        matched_plans = {
            row["layer"]: row for row in json.loads(Path(args.matched_cta_config).read_text())["layers"]
        }
        assert set(matched_plans) == set(range(36))
        assert all(row["matched_ctas"] == row["matched_splits"] * 8 for row in matched_plans.values())
    fixed_params = None
    if args.fixed_thresholds:
        fixed_config = json.loads(Path(args.fixed_thresholds).read_text())
        header_hash = hashlib.sha256(HEADER.read_bytes()).hexdigest()
        assert fixed_config["kernel_sha256"] == header_hash
        fixed_params = {
            phase: {int(k): v for k, v in rows.items()} for phase, rows in fixed_config["params"].items()
        }
        assert all(set(rows) == set(range(36)) for rows in fixed_params.values())
        assert all(0 <= row["lambda"] < 1 for rows in fixed_params.values() for row in rows.values())
    torch.set_grad_enabled(False)
    torch.manual_seed(2026)
    adapter = ExperimentAdapter(
        split=args.split,
        our_target=args.our_target,
        matched_plans=matched_plans,
        fixed_params=fixed_params,
    )
    model, tok = load_model("8b", adapter)
    text_path = ROOT / "data/tinyshakespeare.txt"
    text = text_path.read_text()
    tokens = tok(text, add_special_tokens=False, return_tensors="pt").input_ids
    assert tokens.shape[1] > args.length + 2
    ids = tokens[:, : args.length + 2].cuda()
    metadata = {
        "source": "https://raw.githubusercontent.com/karpathy/char-rnn/master/data/tinyshakespeare/input.txt",
        "text_sha256": hashlib.sha256(text_path.read_bytes()).hexdigest(),
        "full_token_count": tokens.shape[1],
        "prefill_tokens": args.length,
        "next_token_ids": ids[0, -2:].tolist(),
        "add_special_tokens": False,
    }
    print(json.dumps(metadata), flush=True)
    # Share a single prefill inside one experiment. Never reuse another model's cache.
    with torch.inference_mode():
        common = model(input_ids=ids[:, : args.length], use_cache=True, logits_to_keep=1).past_key_values
    for layer in common.layers:
        layer.keys, layer.values = layer.keys.cpu(), layer.values.cpu()
    gc.collect()
    torch.cuda.empty_cache()
    result = {
        "input": metadata,
        "initial_blasst_split_kv_size": args.split,
        "our_splits": "per-layer matched CTA" if matched_plans or fixed_params else 16,
        "our_target": None if fixed_params else args.our_target,
        "matched_cta_config": args.matched_cta_config,
        "fixed_thresholds": args.fixed_thresholds,
        "trace_prefix": args.trace_prefix,
        "prefix_policy": "fixed per-layer config"
        if fixed_params
        else (
            "fixed historical 4/8 tiles"
            if matched_plans
            else "smallest of 4/8/16/32 fronted tiles permitting target; replicated QK seed per partition, excluded from eligible tile counts but included in timing"
        ),
        "threshold_scope": "frozen config; no threshold search"
        if fixed_params
        else "per-layer/per-step, calibrated on this exact input outside timing",
        "timing": "second decode only; CUDA events include model, page-table copy, candidate collection and fronting; cache fork and calibration excluded",
        "arms": {},
        "prefill": [],
    }
    for tag, counts in adapter.counts.items():
        if tag[0] == "prefill":
            result["prefill"].append({"layer": tag[2], "a": adapter.thresholds[tag], "stats": counts})
    logits = {}
    for mode in ("dense", "blasst", "ours"):
        adapter.mode, adapter.step = mode, 1
        adapter.search, adapter.capture = True, False
        cache = copy.deepcopy(common)
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.cuda(), layer.values.cuda()
        with torch.inference_mode():
            model(
                input_ids=ids[:, args.length : args.length + 1],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            adapter.step, adapter.capture = 2, mode != "dense"
            out = model(
                input_ids=ids[:, args.length + 1 : args.length + 2],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
        logits[mode] = out.logits.cpu()
        del out
        if mode != "dense":
            torch.save(adapter.traces, f"{args.trace_prefix}_{mode}.pt")
            adapter.traces = []
        adapter.search, adapter.capture = False, False
        samples = []
        # Every replay starts from the identical post-decode-one cache/order.
        for iteration in range(args.warmup + args.repeat):
            adapter.debug_replay = iteration < args.warmup and mode != "dense"
            cache.crop(args.length + 1)
            start, end = torch.cuda.Event(enable_timing=True), torch.cuda.Event(enable_timing=True)
            torch.cuda.synchronize()
            start.record()
            with torch.inference_mode():
                measured = model(
                    input_ids=ids[:, args.length + 1 : args.length + 2],
                    past_key_values=cache,
                    use_cache=True,
                    logits_to_keep=1,
                )
            end.record()
            end.synchronize()
            if not torch.equal(measured.logits.cpu(), logits[mode]):
                replay_error = error_metrics(measured.logits.cpu(), logits[mode])
                print(
                    json.dumps({"replay_mode": mode, "iteration": iteration, "error": replay_error}),
                    flush=True,
                )
                torch.save(
                    {
                        "expected": logits[mode],
                        "actual": measured.logits.cpu(),
                        "plans": list(adapter.plans.items()),
                    },
                    Path(args.output).with_suffix(".replay_mismatch.pt"),
                )
                raise AssertionError("Replay changed second-token logits; see diagnostic")
            if iteration >= args.warmup:
                samples.append(start.elapsed_time(end))
            del measured
        row = {"decode2_model_ms_median": float(np.median(samples)), "samples_ms": samples}
        if mode != "dense":
            counts = [adapter.counts[(mode, 2, i)] for i in range(model.config.num_hidden_layers)]
            row["actual_skip_rate"] = sum(s[0] for s in counts) / sum(s[1] for s in counts)
            row["per_layer"] = [
                {"layer": i, "a": adapter.thresholds[(mode, 2, i)], "stats": s}
                for i, s in enumerate(counts)
            ]
            row["error_vs_dense"] = error_metrics(logits[mode], logits["dense"])
            row["top1_matches_dense"] = bool(
                torch.equal(logits[mode].argmax(-1), logits["dense"].argmax(-1))
            )
        result["arms"][mode] = row
        Path(args.output).parent.mkdir(parents=True, exist_ok=True)
        Path(args.output).write_text(json.dumps(result, indent=2))
        print(
            json.dumps(
                {"mode": mode, **{k: v for k, v in row.items() if k not in ("per_layer", "samples_ms")}}
            ),
            flush=True,
        )
        del cache
        gc.collect()
        torch.cuda.empty_cache()
    if fixed_params:
        # Table 2 compares C4 logits against the native planner. The timed dense arm uses 4096.
        adapter.mode, adapter.split = "dense", None
        adapter.search = adapter.capture = adapter.debug_replay = False
        cache = copy.deepcopy(common)
        for layer in cache.layers:
            layer.keys, layer.values = layer.keys.cuda(), layer.values.cuda()
        with torch.inference_mode():
            for step in (1, 2):
                adapter.step = step
                token = ids[:, args.length + step - 1 : args.length + step]
                native = model(input_ids=token, past_key_values=cache, use_cache=True, logits_to_keep=1)
        reference = native.logits.cpu()
        result["native_dense_errors"] = {arm: error_metrics(logits[arm], reference) for arm in logits}
        result["native_dense_top1"] = {
            arm: torch.equal(logits[arm].argmax(-1), reference.argmax(-1)) for arm in logits
        }
    result["decode2_model_speedup"] = (
        result["arms"]["blasst"]["decode2_model_ms_median"]
        / result["arms"]["ours"]["decode2_model_ms_median"]
    )
    Path(args.output).write_text(json.dumps(result, indent=2))
    print(json.dumps({"complete": args.output, "speedup": result["decode2_model_speedup"]}), flush=True)


if __name__ == "__main__":
    main()
