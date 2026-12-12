"""One checkpointed GovReport batch: Qwen3-4B BF16, common BLASST prefill.

Dense decode supplies calibration queries for the two pilot operating points.
Fronting uses the corresponding frozen BLASST threshold divided by five or four.
All three methods generate freely and score against the original summaries.
"""

import argparse
import hashlib
import json
import math
import os
import statistics
import time
from pathlib import Path

import torch
from rouge_score import rouge_scorer
from transformers.cache_utils import Cache
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from fronting.batch_decode import FA2Batch, OurBatch, append_cache
from fronting.blasst_fa2 import PagedFA2
from scripts.models import ROOT, load_model
from scripts.models import assets as model_assets

BATCH, CAPACITY, MAX_NEW = 8, 16384, 1024
SAMPLE_STEPS = {0, 31, 127, 255, 511, 767, 1022}


def atomic_json(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    with tmp.open("w") as f:
        json.dump(obj, f, ensure_ascii=False, indent=2)
        f.write("\n")
        f.flush()
        os.fsync(f.fileno())
    tmp.replace(path)


class NHDCache(Cache):
    def __init__(self, layers, batch=BATCH, capacity=CAPACITY, hk=8, dim=128):
        super().__init__(layers=[])
        self.batch, self.capacity, self.hk, self.dim = batch, capacity, hk, dim
        self.k = [
            torch.empty((batch, capacity, hk, dim), device="cuda", dtype=torch.bfloat16)
            for _ in range(layers)
        ]
        self.v = [torch.empty_like(x) for x in self.k]
        self.before = [0] * batch
        self.prefill_row = None
        self.prefill_start = self.prefill_end = 0
        self.before_gpu = None
        self.current_gpu = None

    def get_seq_length(self, layer_idx=0):
        return max(self.before)

    def update(self, key_states, value_states, layer_idx, cache_kwargs=None):
        k, v = self.k[layer_idx], self.v[layer_idx]
        if self.prefill_row is not None:
            row, start, end = self.prefill_row, self.prefill_start, self.prefill_end
            k[row, start:end].copy_(key_states[0].transpose(0, 1))
            v[row, start:end].copy_(value_states[0].transpose(0, 1))
            return k[row : row + 1, :end].transpose(1, 2), v[row : row + 1, :end].transpose(1, 2)
        append_cache[(self.batch, self.hk)](
            key_states,
            value_states,
            k,
            v,
            self.before_gpu,
            self.capacity,
            self.hk,
            key_states.stride(0),
            key_states.stride(1),
            value_states.stride(0),
            value_states.stride(1),
        )
        return k.transpose(1, 2), v.transpose(1, 2)

    def snapshot(self, lengths):
        return {"lengths": list(lengths), "k": [x.cpu() for x in self.k], "v": [x.cpu() for x in self.v]}

    def restore(self, snapshot):
        for dst, src in zip(self.k, snapshot["k"]):
            dst.copy_(src)
        for dst, src in zip(self.v, snapshot["v"]):
            dst.copy_(src)
        self.before = list(snapshot["lengths"])
        self.prefill_row = None
        torch.cuda.synchronize()


class Adapter:
    def __init__(self, cache, prefill_params, our_divisor=5):
        self.cache = cache
        self.workspace = torch.empty(256 << 20, device="cuda", dtype=torch.uint8)
        self.prefill = PagedFA2(True, self.workspace)
        self.prefill_params = prefill_params
        self.our_divisor = our_divisor
        self.mode = "dense"
        self.params = None
        self.pool = {}
        self.ours = {}
        self.orders = {}
        self.front_buffers = {}
        self.capture = False
        self.step = 0
        self.active = []
        self.queries = {i: [] for i in range(36)}

    def reset(self, mode, params):
        self.mode, self.params = mode, params
        self.orders = {}
        self.front_buffers = {}
        if mode == "ours":
            canonical = torch.arange(BATCH * CAPACITY, device="cuda", dtype=torch.int32).reshape(
                BATCH, CAPACITY
            )
            for layer in range(36):
                self.orders[layer] = canonical.clone()
                self.front_buffers[layer] = torch.empty_like(canonical)

    def prepare(self):
        lengths = [n + 1 for n in self.cache.before]
        self.lengths = lengths
        self.cache.before_gpu = torch.tensor(self.cache.before, device="cuda", dtype=torch.int32)
        self.cache.current_gpu = torch.tensor(lengths, device="cuda", dtype=torch.int32)
        if self.mode in ("dense", "blasst"):
            splits = {4096} if self.mode == "dense" else {p["split_size"] for p in self.params.values()}
            for split in splits:
                key = (self.mode, split)
                if key not in self.pool:
                    self.pool[key] = FA2Batch(self.workspace, self.mode != "dense", split)
                self.pool[key].plan(lengths, list(range(BATCH)), CAPACITY)
        else:
            self.metadata = {
                split: OurBatch.metadata(lengths, split)
                for split in {p["split_size"] for p in self.params.values()}
            }

    def __call__(self, module, query, key, value, attention_mask, scaling=None, **kwargs):
        layer = module.layer_idx
        if self.cache.prefill_row is not None:
            _, h, nq, _d = query.shape
            q, k, v = query[0].transpose(0, 1), key[0].transpose(0, 1), value[0].transpose(0, 1)
            n = k.shape[0]
            self.prefill.plan(1, nq, n, h, k.shape[1], causal=True)
            lam = self.prefill_params[str(layer)]["lambda"]
            return self.prefill.run(q, k, v, a=lam * n).unsqueeze(0), None
        assert query.shape[:3] == (BATCH, 32, 1)
        q = query[:, :, 0, :]
        k, v = self.cache.k[layer].view(-1, 8, 128), self.cache.v[layer].view(-1, 8, 128)
        if self.capture and self.step in SAMPLE_STEPS:
            rows = [i for i, active in enumerate(self.active) if active]
            if rows:
                self.queries[layer].append(
                    {
                        "step": self.step,
                        "rows": rows,
                        "lengths": [self.lengths[i] for i in rows],
                        "q": q[rows].clone(),
                    }
                )
        if self.mode == "dense":
            out = self.pool[("dense", 4096)].run(q, k, v)
        elif self.mode == "blasst":
            p = self.params[layer]
            out = self.pool[("blasst", p["split_size"])].run(q, k, v, p["lambda"])
        else:
            p = self.params[layer]
            if layer not in self.ours:
                self.ours[layer] = OurBatch(BATCH, CAPACITY)
            op = self.ours[layer]
            out = op.run(
                q,
                k,
                v,
                self.orders[layer],
                self.cache.current_gpu,
                self.metadata[p["split_size"]],
                p["split_size"],
                p["lambda"] / self.our_divisor,
                prefix=4,
            )
            op.front(self.orders[layer], self.cache.current_gpu, self.front_buffers[layer])
            self.orders[layer], self.front_buffers[layer] = self.front_buffers[layer], self.orders[layer]
        return out.unsqueeze(1), None


def prefill_batch(model, cache, prompts, *, log_rows):
    """Build the shared cache and first token. Exclude snapshot copies from timing."""
    first = []
    torch.cuda.synchronize()
    prefill_start = time.perf_counter()
    for row, prompt in enumerate(prompts):
        ids = torch.tensor([prompt["input_ids"]], device="cuda")
        for start in range(0, ids.shape[1], 1024):
            end = min(start + 1024, ids.shape[1])
            cache.prefill_row, cache.prefill_start, cache.prefill_end = row, start, end
            out = model(
                input_ids=ids[:, start:end],
                past_key_values=cache,
                use_cache=True,
                position_ids=torch.arange(start, end, device="cuda")[None, :],
                cache_position=torch.arange(start, end, device="cuda"),
                attention_mask={"full_attention": None},
                logits_to_keep=1,
            )
            torch.cuda.synchronize()
            cache.before[row] = end
        first.append(out.logits[0, -1].argmax().item())
        if log_rows:
            print(json.dumps({"stage": "prefill", "row": row, "tokens": ids.shape[1]}), flush=True)
    torch.cuda.synchronize()
    prefill_seconds = time.perf_counter() - prefill_start
    cache.prefill_row = None
    snapshot = cache.snapshot([p["input_tokens"] for p in prompts])
    first_ids = torch.tensor(first, device="cuda")
    return snapshot, first_ids, prefill_seconds


def forward_step(model, cache, adapter, tokens):
    adapter.prepare()
    positions = cache.before_gpu.long().unsqueeze(1)
    out = model(
        input_ids=tokens[:, None],
        past_key_values=cache,
        use_cache=True,
        position_ids=positions,
        cache_position=positions.max().reshape(1),
        attention_mask={"full_attention": None},
        logits_to_keep=1,
    )
    cache.before = [n + 1 for n in cache.before]
    return out.logits[:, 0, :]


def generate(model, tok, cache, adapter, snapshot, first_ids, mode, params, capture=False):
    cache.restore(snapshot)
    adapter.reset(mode, params)
    adapter.capture = False
    current = first_ids.clone()
    # Compile/warm outside timing, then return to the identical prefill state.
    for _ in range(2):
        current = forward_step(model, cache, adapter, current).argmax(-1)
    cache.restore(snapshot)
    adapter.reset(mode, params)
    adapter.capture = capture
    if hasattr(adapter, "begin_pruning_replay"):
        adapter.begin_pruning_replay()
    generated = [[int(x)] for x in first_ids.cpu().tolist()]
    eos = tok.eos_token_id
    done = [x[0] == eos for x in generated]
    current = first_ids.clone()
    steps = 0
    torch.cuda.synchronize()
    start = time.perf_counter()
    while steps < MAX_NEW - 1 and not all(done):
        adapter.step = steps
        adapter.active = [not x for x in done]
        logits = forward_step(model, cache, adapter, current)
        ids = logits.argmax(-1)
        host = ids.cpu().tolist()
        for i, token in enumerate(host):
            if not done[i]:
                generated[i].append(int(token))
                done[i] = token == eos
        current = torch.where(torch.tensor(done, device="cuda"), tok.pad_token_id, ids)
        steps += 1
        if steps % 64 == 0:
            print(
                json.dumps({"stage": "generate", "arm": mode, "step": steps, "finished": sum(done)}),
                flush=True,
            )
    torch.cuda.synchronize()
    elapsed = time.perf_counter() - start
    adapter.capture = False
    return {
        "decode_seconds": elapsed,
        "decode_steps": steps,
        "decode_ms_per_step": elapsed / max(steps, 1) * 1000,
        "generated_ids": generated,
        "truncated": [not x for x in done],
        "output_tokens": [len(x) for x in generated],
    }


def score_result(result, tok, prompts):
    scorer = rouge_scorer.RougeScorer(["rougeL"], use_stemmer=True)
    scores = []
    outputs = []
    for ids, prompt in zip(result["generated_ids"], prompts):
        text = tok.decode(ids, skip_special_tokens=True).strip()
        score = scorer.score(prompt["reference"], text)["rougeL"].fmeasure * 100
        scores.append(score)
        outputs.append(text)
    result.update({"rougeL": statistics.mean(scores), "per_example_rougeL": scores, "outputs": outputs})
    return result


def fit_thresholds(adapter, cache, run_dir, target=0.75, our_divisor=5):
    stats = torch.zeros(12, device="cuda", dtype=torch.int64)
    params = {}
    for layer in range(36):
        samples = adapter.queries[layer]
        assert samples
        k, v = cache.k[layer].view(-1, 8, 128), cache.v[layer].view(-1, 8, 128)
        for split in (4096, 8192, 16384, 0):
            ops = []
            for sample in samples:
                op = FA2Batch(adapter.workspace, True, split)
                op.plan(sample["lengths"], sample["rows"], CAPACITY)
                ops.append(op)

            def measure(lam, ops=ops, samples=samples, k=k, v=v):
                stats.zero_()
                for op, sample in zip(ops, samples):
                    op.run(sample["q"], k, v, lam, stats)
                s = stats.tolist()
                return s[0] / s[1], s

            maximum, counts = measure(0.999999)
            if maximum >= target - 0.002 or split == 0:
                break
        best = (0.999999, maximum, counts)
        if maximum >= target - 0.002:
            low, high = -24.0, math.log2(0.999999)
            for _ in range(28):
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
        params[layer] = {
            "lambda": lam,
            "our_lambda": lam / our_divisor,
            "split_size": split,
            "calibration_skip_rate": rate,
            "stats": counts,
            "sampled_steps": [s["step"] for s in samples],
            "calibration_rows_per_step": [len(s["rows"]) for s in samples],
        }
        atomic_json(
            run_dir / "thresholds.json",
            {
                "target": target,
                "our_divisor": our_divisor,
                "source": "this pilot batch dense decode traces",
                "in_sample_calibration": True,
                "per_layer": params,
            },
        )
        print(
            json.dumps(
                {
                    "stage": "calibrate",
                    "layer": layer,
                    **{
                        k: v
                        for k, v in params[layer].items()
                        if k not in ("stats", "sampled_steps", "calibration_rows_per_step")
                    },
                }
            ),
            flush=True,
        )
    return params


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--run-dir", required=True, type=Path)
    parser.add_argument("--blasst-target", type=float, default=0.75)
    parser.add_argument("--our-divisor", type=float, default=5)
    parser.add_argument(
        "--prompt-file", required=True, type=Path, help="Reuse an existing batch exactly"
    )
    parser.add_argument(
        "--measure-pruning",
        action="store_true",
        help="Separate full replay after all performance measurements",
    )
    args = parser.parse_args()
    if not 0 < args.blasst_target < 1 or args.our_divisor < 1:
        parser.error("Invalid pruning target or threshold divisor")
    run_dir = args.run_dir
    run_dir.mkdir(parents=True, exist_ok=True)
    assert not (run_dir / "complete.json").exists(), "Pilot already complete; use a new run directory"
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261127)
    assets = model_assets("4b")
    model, tok = load_model("4b")
    prompts = json.loads(args.prompt_file.read_text())
    assert len(prompts) == BATCH and all(
        8192 <= len(p["input_ids"]) <= CAPACITY - MAX_NEW for p in prompts
    )
    atomic_json(run_dir / "prompts.json", prompts)
    protocol = {
        "model": assets,
        "batch_size": BATCH,
        "capacity": CAPACITY,
        "max_new_tokens": MAX_NEW,
        "thinking": False,
        "sampling": "greedy",
        "scoring": "ROUGE-L F1 * 100, Porter stemming",
        "input_tokens": [p["input_tokens"] for p in prompts],
        "reference_tokens": [p["reference_tokens"] for p in prompts],
        "prefill": "identical BLASST chunked prefill, fixed prior prefill lambda; fork copies excluded",
        "prefill_chunk_size": 1024,
        "calibration": f"in-sample on one dense pilot batch, target {args.blasst_target:.1%} per-layer tile skips",
        "blasst_target": args.blasst_target,
        "our_divisor": args.our_divisor,
        "our_rule": f"all decode steps use frozen BLASST lambda / {args.our_divisor:g}; prefix=4 and matched partitions",
        "pruning_measurement": "separate post-timing exact generated-path replay"
        if args.measure_pruning
        else None,
        "timing": "wall-clock complete decode includes model, planning, cache append, candidate collection/fronting, EOS host checks; excludes prefill, calibration, warmup, cache fork",
        "decode_speedup_metric": "ratio of mean batched decode-step latency; raw elapsed and useful tokens/s also saved",
        "source_sha256": {
            name: hashlib.sha256((ROOT / name).read_bytes()).hexdigest()
            for name in ("fronting/batch_decode.py", "scripts/govreport4b_batch8.py")
        },
    }
    atomic_json(run_dir / "protocol.json", protocol)
    print(
        json.dumps(
            {
                "stage": "selected",
                "input_tokens": protocol["input_tokens"],
                "reference_tokens": protocol["reference_tokens"],
            }
        ),
        flush=True,
    )
    cache = NHDCache(36)
    prefill = json.loads((ROOT / "configs/calibration10_gsm8k16k.json").read_text())["params"]["prefill"]
    adapter = Adapter(cache, prefill, our_divisor=args.our_divisor)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = adapter
    snapshot, first_ids, prefill_seconds = prefill_batch(model, cache, prompts, log_rows=True)
    baseline = score_result(
        generate(model, tok, cache, adapter, snapshot, first_ids, "dense", None, True), tok, prompts
    )
    baseline["prefill_seconds"] = prefill_seconds
    atomic_json(run_dir / "batch_000_dense.json", baseline)
    print(
        json.dumps(
            {
                "stage": "baseline_saved",
                "rougeL": baseline["rougeL"],
                "decode_seconds": baseline["decode_seconds"],
            }
        ),
        flush=True,
    )
    params = fit_thresholds(adapter, cache, run_dir, args.blasst_target, args.our_divisor)
    # Re-run the same baseline with capture disabled for unbiased timing.
    clean = generate(model, tok, cache, adapter, snapshot, first_ids, "dense", None, False)
    assert clean["generated_ids"] == baseline["generated_ids"], "Dense replay changed tokens"
    baseline["capture_decode_seconds"] = baseline["decode_seconds"]
    for key in ("decode_seconds", "decode_steps", "decode_ms_per_step"):
        baseline[key] = clean[key]
    baseline["timing_replay_tokens_equal"] = True
    del clean
    atomic_json(run_dir / "batch_000_dense.json", baseline)
    results = {"dense": baseline}
    for mode in ("blasst", "ours"):
        row = score_result(
            generate(model, tok, cache, adapter, snapshot, first_ids, mode, params), tok, prompts
        )
        row["prefill_seconds"] = prefill_seconds
        row["decode_latency_speedup_vs_dense"] = (
            baseline["decode_ms_per_step"] / row["decode_ms_per_step"]
        )
        row["decode_elapsed_speedup_vs_dense"] = baseline["decode_seconds"] / row["decode_seconds"]
        row["end_to_end_speedup_vs_dense"] = (prefill_seconds + baseline["decode_seconds"]) / (
            prefill_seconds + row["decode_seconds"]
        )
        row["useful_generated_tokens_per_second"] = sum(row["output_tokens"]) / row["decode_seconds"]
        if mode == "ours":
            row["decode_latency_speedup_vs_blasst"] = (
                results["blasst"]["decode_ms_per_step"] / row["decode_ms_per_step"]
            )
            row["end_to_end_speedup_vs_blasst"] = (
                prefill_seconds + results["blasst"]["decode_seconds"]
            ) / (prefill_seconds + row["decode_seconds"])
        results[mode] = row
        atomic_json(run_dir / f"batch_000_{mode}.json", row)
        atomic_json(run_dir / "batch_000_results.json", results)
        print(
            json.dumps(
                {
                    "stage": "batch_saved",
                    "arm": mode,
                    "rougeL": row["rougeL"],
                    "decode_latency_speedup_vs_dense": row["decode_latency_speedup_vs_dense"],
                    "end_to_end_speedup_vs_dense": row["end_to_end_speedup_vs_dense"],
                }
            ),
            flush=True,
        )
    summary = {
        arm: {
            k: v for k, v in row.items() if k not in ("generated_ids", "outputs", "per_example_rougeL")
        }
        for arm, row in results.items()
    }
    summary["peak_gpu_allocated_GiB"] = torch.cuda.max_memory_allocated() / 2**30
    if args.measure_pruning:
        from scripts.pruning_replay import PruningAdapter

        replay_adapter = PruningAdapter(cache, prefill, our_divisor=args.our_divisor)
        ALL_ATTENTION_FUNCTIONS["sdpa"] = replay_adapter
        replay = generate(model, tok, cache, replay_adapter, snapshot, first_ids, "ours", params)
        assert replay["generated_ids"] == results["ours"]["generated_ids"], (
            "Pruning replay changed generated tokens"
        )
        pruning = replay_adapter.pruning_summary()
        pruning.update(
            {
                "generated_tokens_exactly_match_timed_run": True,
                "used_for_speed_measurement": False,
                "replay_steps": replay["decode_steps"],
            }
        )
        atomic_json(run_dir / "our_actual_pruning.json", pruning)
        summary["our_actual_pruning"] = pruning
        ALL_ATTENTION_FUNCTIONS["sdpa"] = adapter
    atomic_json(run_dir / "complete.json", summary)
    print(json.dumps({"complete": True, "summary": summary}), flush=True)


if __name__ == "__main__":
    main()
