"""Joint per-layer calibration on ten disjoint GSM8K-train 16K prompts.

Capture representative sparse-branch QKV using frozen bootstrap thresholds,
fit one shared threshold per layer/phase over all ten traces, then run complete
forwards with those thresholds frozen on the ten prompts and held-out text.
Only decode thresholds are refit. Shakespeare supplies the bootstrap and fixed prefill.
"""

import argparse
import copy
import gc
import hashlib
import json
import math
from pathlib import Path

import torch

from fronting.blasst_fa2 import (
    IMPLEMENTATION,
    SPARSITY_DEFINITION,
    PagedFA2,
    error_metrics,
)
from fronting.our_method import OurPagedFA2, front_candidates
from fronting.our_triton import OurTriton
from scripts.models import HEADER, ROOT, load_model

LENGTH = 16384
CORPUS = Path.cwd()
PROMPTS = ROOT / "data/gsm8k16k.json"
CONFIG = CORPUS / "calibration.json"
RESULT = CORPUS / "verification.json"


def save_json(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, indent=2, ensure_ascii=False) + "\n")
    temporary.replace(path)


def bootstrap_config():
    # The original traces were captured with Shakespeare-derived C2 thresholds.
    old = json.loads((ROOT / "configs/bootstrap.json").read_text())
    plans = json.loads((ROOT / "configs/matched_cta.json").read_text())["layers"]
    result = {phase: {} for phase in ("prefill", "first", "blasst", "ours")}
    for plan in plans:
        i = plan["layer"]
        result["prefill"][i] = {"lambda": old["prefill"][i]}
        for phase in ("first", "blasst", "ours"):
            result[phase][i] = {
                "lambda": old["ours" if phase == "ours" else "blasst"][i],
                "split_size": plan["blasst_split_size"],
                "splits": plan["matched_splits"],
                "prefix_tiles": plan["prefix_tiles"] if phase == "ours" else 0,
            }
    return result


def numeric_keys(config):
    return {phase: {int(k): v for k, v in rows.items()} for phase, rows in config.items()}


class CorpusAdapter:
    def __init__(self, params):
        self.workspace = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
        self.params = params
        self.ops, self.orders, self.last = {}, {}, {}
        self.stats = torch.zeros(12, device="cuda", dtype=torch.int64)
        self.mode, self.step = "prefill", 0
        self.capture_dir = None

    def __call__(self, module, query, key, value, attention_mask, scaling=None, **kwargs):
        b, h, nq, d = query.shape
        assert b == 1 and d == 128
        layer = module.layer_idx
        q, k, v = query[0].transpose(0, 1), key[0].transpose(0, 1), value[0].transpose(0, 1)
        n, hk = k.shape[:2]
        phase = (
            "prefill"
            if nq > 1
            else ("dense" if self.mode == "dense" else ("first" if self.step == 1 else self.mode))
        )
        tag = (phase, self.step, layer)
        params = self.params[phase][layer] if phase != "dense" else {}
        if tag not in self.ops:
            if phase == "ours":
                op = OurTriton(self.workspace, splits=params["splits"], prefix=params["prefix_tiles"])
            elif phase == "first":
                op = OurPagedFA2(self.workspace)
            else:
                op = PagedFA2(phase != "dense", self.workspace, mma_kv=2 if nq == 1 else 0)
            self.ops[tag] = op
        op = self.ops[tag]
        split = params.get("split_size")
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
        order = self.orders[layer] if phase == "ours" else None
        if order is not None:
            op.wrapper._paged_kv_indices_buf.copy_(order)
        a = params.get("lambda", 0.0) * n
        if nq == 1 and phase != "dense":
            self.stats.zero_()
            measured = op.run(q, k, v, a=a, stats=self.stats)
            counts = self.stats.tolist()
            out = op.run(q, k, v, a=a)
            assert torch.equal(measured, out), (phase, layer, "stats/perf mismatch")
            self.last.setdefault(phase, {})[layer] = counts
            if self.capture_dir is not None:
                folder = self.capture_dir / phase / f"layer_{layer:02d}"
                folder.mkdir(parents=True, exist_ok=True)
                torch.save(
                    {
                        "q": q.cpu(),
                        "k": k.cpu(),
                        "v": v.cpu(),
                        "order": order.cpu() if order is not None else None,
                        "layer": layer,
                        "lambda": params["lambda"],
                        "stats": counts,
                    },
                    folder / f"prompt_{self.prompt_id:02d}.pt",
                )
        else:
            out = op.run(q, k, v, a=a)
        if phase in ("first", "ours"):
            if order is None:
                order = op.wrapper._paged_kv_indices_buf
            front = front_candidates(order, op.candidates, append=True)
            if phase == "first":
                self.orders[layer] = front
        return out.unsqueeze(0), None


def gpu_cache(common):
    cache = copy.deepcopy(common)
    for layer in cache.layers:
        layer.keys, layer.values = layer.keys.cuda(), layer.values.cuda()
    return cache


def run_prompt(model, adapter, prompt, evaluate):
    ids = torch.tensor([prompt["input_ids"]], dtype=torch.long, device="cuda")
    adapter.orders, adapter.last = {}, {}
    adapter.mode, adapter.step = "prefill", 0
    with torch.inference_mode():
        common = model(input_ids=ids[:, :LENGTH], use_cache=True, logits_to_keep=1).past_key_values
        for layer in common.layers:
            layer.keys, layer.values = layer.keys.cpu(), layer.values.cpu()
        logits = {}
        if evaluate:
            cache = gpu_cache(common)
            adapter.mode, adapter.step = "dense", 1
            model(
                input_ids=ids[:, LENGTH : LENGTH + 1],
                past_key_values=cache,
                use_cache=True,
                logits_to_keep=1,
            )
            adapter.step = 2
            logits["dense"] = model(
                input_ids=ids[:, LENGTH + 1 :], past_key_values=cache, use_cache=True, logits_to_keep=1
            ).logits.cpu()
            del cache
        cache = gpu_cache(common)
        adapter.mode, adapter.step = "blasst", 1
        model(
            input_ids=ids[:, LENGTH : LENGTH + 1],
            past_key_values=cache,
            use_cache=True,
            logits_to_keep=1,
        )
        adapter.step = 2
        for arm in ("blasst", "ours"):
            adapter.mode = arm
            cache.crop(LENGTH + 1)
            logits[arm] = model(
                input_ids=ids[:, LENGTH + 1 :], past_key_values=cache, use_cache=True, logits_to_keep=1
            ).logits.cpu()
        del cache, common
    row = {
        "prompt_id": prompt["prompt_id"],
        "phases": {
            phase: {
                "per_layer_counts": [adapter.last[phase][i] for i in range(36)],
                "actual_skip_rate": sum(s[0] for s in adapter.last[phase].values())
                / sum(s[1] for s in adapter.last[phase].values()),
            }
            for phase in ("first", "blasst", "ours")
        },
    }
    if evaluate:
        row["error_vs_dense"] = {
            arm: error_metrics(logits[arm], logits["dense"]) for arm in ("blasst", "ours")
        }
        row["top1_matches_dense"] = {
            arm: bool(torch.equal(logits[arm].argmax(-1), logits["dense"].argmax(-1)))
            for arm in ("blasst", "ours")
        }
    gc.collect()
    torch.cuda.empty_cache()
    return row


def capture():
    params = bootstrap_config()
    adapter = CorpusAdapter(params)
    model, _tok = load_model("8b", adapter)
    prompts = json.loads(PROMPTS.read_text())
    for prompt in prompts:
        done = CORPUS / f"capture_{prompt['prompt_id']:02d}.json"
        if done.exists():
            continue
        adapter.capture_dir = CORPUS / "traces"
        adapter.prompt_id = prompt["prompt_id"]
        row = run_prompt(model, adapter, prompt, evaluate=False)
        save_json(done, row)
        print(
            json.dumps(
                {
                    "stage": "capture",
                    "prompt": prompt["prompt_id"],
                    "rates": {k: v["actual_skip_rate"] for k, v in row["phases"].items()},
                }
            ),
            flush=True,
        )


def fit_layer(params, phase, layer, workspace, stats, diagnostics):
    paths = sorted((CORPUS / "traces" / phase / f"layer_{layer:02d}").glob("prompt_*.pt"))
    assert len(paths) == 10, (phase, layer, paths)
    traces = [torch.load(p, weights_only=True) for p in paths]
    gpu = [{k: (v.cuda() if isinstance(v, torch.Tensor) else v) for k, v in t.items()} for t in traces]
    n, hk = gpu[0]["k"].shape[:2]
    h = gpu[0]["q"].shape[1]
    if phase == "ours":
        params[phase][layer]["split_size"] = params["blasst"][layer]["split_size"]
        params[phase][layer]["splits"] = params["blasst"][layer]["splits"]
        op = OurTriton(
            workspace, splits=params[phase][layer]["splits"], prefix=params[phase][layer]["prefix_tiles"]
        )
    else:
        op = OurPagedFA2(workspace) if phase == "first" else PagedFA2(True, workspace, mma_kv=2)
    target = 0.8 if phase == "ours" else 0.75

    def plan(split):
        op.plan(
            1, 1, n, h, hk, causal=False, fixed_split_size=split or None, disable_split_kv=split == 0
        )

    def measure(lam):
        stats.zero_()
        for t in gpu:
            if t["order"] is not None:
                op.wrapper._paged_kv_indices_buf.copy_(t["order"])
            op.run(t["q"], t["k"], t["v"], a=lam * n, stats=stats)
        counts = stats.tolist()
        return counts[0] / counts[1], counts

    plan(params[phase][layer]["split_size"])
    max_rate, max_counts = measure(0.999999)
    if phase != "ours":
        for split in (8192, 16384, 0):
            if max_rate >= target - 0.002:
                break
            params[phase][layer]["split_size"] = split
            params[phase][layer]["splits"] = math.ceil(n / split) if split else 1
            plan(split)
            max_rate, max_counts = measure(0.999999)
    best = (0.999999, max_rate, max_counts)
    low, high = -24.0, math.log2(0.999999)
    if max_rate >= target - 0.002:
        for _ in range(30):
            mid = (low + high) / 2
            lam = 2**mid
            rate, counts = measure(lam)
            if abs(rate - target) < abs(best[1] - target):
                best = (lam, rate, counts)
            if abs(rate - target) < 0.001:
                break
            if rate < target:
                low = mid
            else:
                high = mid
    lam, rate, counts = best
    params[phase][layer].update(
        {
            "lambda": lam,
            "a_at_calibration_length": lam * n,
            "calibration_length": n,
            "target": target,
            "actual_trace_skip_rate": rate,
            "stats": counts,
            "num_prompts": 10,
            "target_attained_within_half_point": abs(rate - target) < 0.005,
        }
    )
    diagnostics.append(
        {
            "phase": phase,
            "layer": layer,
            "target": target,
            "rate": rate,
            "lambda": lam,
            "split_size": params[phase][layer]["split_size"],
            "max_rate": max_rate,
        }
    )
    print(json.dumps({"stage": "fit", **diagnostics[-1]}), flush=True)
    save_json(CORPUS / "fit_progress.json", diagnostics)


def fit():
    params = bootstrap_config()
    workspace = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
    stats = torch.zeros(12, device="cuda", dtype=torch.int64)
    diagnostics = []
    for phase in ("first", "blasst", "ours"):
        for layer in range(36):
            fit_layer(params, phase, layer, workspace, stats, diagnostics)
            gc.collect()
            torch.cuda.empty_cache()
    prompts = json.loads(PROMPTS.read_text())
    payload = {
        "schema": "per_layer_per_phase_lambda_v1",
        "num_calibration_prompts": 10,
        "dataset": "openai/gsm8k train; disjoint concatenated real problem/solution examples",
        "prompt_token_hashes": [p["token_sha256"] for p in prompts],
        "context_length": LENGTH,
        "math500_used_for_calibration": False,
        "shakespeare_used_for_bootstrap_and_prefill": True,
        "fit_scope": "joint skipped/eligible tile counts over 10 bootstrap QKV traces per layer and phase; no averaging of independently fitted thresholds",
        "bootstrap": "previous single-prompt thresholds frozen during representative-trace capture",
        "prefill": "shared fixed historical sparse-prefill thresholds; not refitted in this decode calibration",
        "legacy_evaluator_compatible": False,
        "valid_for_current_kernel": True,
        "implementation": IMPLEMENTATION,
        "sparsity_definition": SPARSITY_DEFINITION,
        "kernel_sha256": hashlib.sha256(HEADER.read_bytes()).hexdigest(),
        "source_sha256": {
            p: hashlib.sha256((ROOT / p).read_bytes()).hexdigest()
            for p in (
                "fronting/our_triton.py",
                "fronting/our_method.py",
                "fronting/blasst_fa2.py",
                "scripts/calibrate_ten_prompts.py",
            )
        },
        "params": params,
    }
    save_json(CONFIG, payload)


def verify():
    calibration = json.loads(CONFIG.read_text())
    adapter = CorpusAdapter(numeric_keys(calibration["params"]))
    model, tok = load_model("8b", adapter)
    prompts = json.loads(PROMPTS.read_text())
    text = (ROOT / "data/tinyshakespeare.txt").read_text()
    tokens = tok(text, add_special_tokens=False).input_ids[: LENGTH + 2]
    heldout = {
        "prompt_id": "heldout_shakespeare",
        "input_ids": tokens,
        "token_sha256": hashlib.sha256(json.dumps(tokens).encode()).hexdigest(),
    }
    assert heldout["token_sha256"] not in calibration["prompt_token_hashes"]
    result = {
        "calibration_config": CONFIG.name,
        "thresholds_frozen_during_verification": True,
        "calibration_prompts": [],
        "heldout": None,
    }
    for prompt in prompts + [heldout]:
        row = run_prompt(model, adapter, prompt, evaluate=True)
        if prompt["prompt_id"] == "heldout_shakespeare":
            result["heldout"] = row
        else:
            result["calibration_prompts"].append(row)
        save_json(RESULT, result)
        print(
            json.dumps(
                {
                    "stage": "verify",
                    "prompt": prompt["prompt_id"],
                    "rates": {k: v["actual_skip_rate"] for k, v in row["phases"].items()},
                    "errors": row["error_vs_dense"],
                    "top1": row["top1_matches_dense"],
                }
            ),
            flush=True,
        )
    result["summary"] = {}
    for phase in ("first", "blasst", "ours"):
        rows = result["calibration_prompts"]
        counts = [s for row in rows for s in row["phases"][phase]["per_layer_counts"]]
        trace_counts = [params["stats"] for params in adapter.params[phase].values()]
        result["summary"][phase] = {
            "fitted_trace_skip_rate": sum(s[0] for s in trace_counts) / sum(s[1] for s in trace_counts),
            "frozen_full_forward_skip_rate": sum(s[0] for s in counts) / sum(s[1] for s in counts),
            "heldout_skip_rate": result["heldout"]["phases"][phase]["actual_skip_rate"],
            "lambda_min": min(p["lambda"] for p in adapter.params[phase].values()),
            "lambda_max": max(p["lambda"] for p in adapter.params[phase].values()),
        }
    save_json(RESULT, result)
    print(json.dumps({"complete": True, "summary": result["summary"]}, indent=2), flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--stage", choices=("capture", "fit", "verify"), required=True)
    args = parser.parse_args()
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    CORPUS.mkdir(parents=True, exist_ok=True)
    {"capture": capture, "fit": fit, "verify": verify}[args.stage]()
