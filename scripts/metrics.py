"""Reduce fresh benchmark files into the same compact schema used for offline plots."""

import json
import statistics
from pathlib import Path


def write(path, value):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(value, ensure_ascii=False) + "\n")


def load(path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def microbenchmark(rows, profile=None):
    result = {}
    for row in rows:
        times = row["timing"]
        result[row["phase"]] = {
            "batch": row["batch"],
            "kv": row["kv_len"],
            "skip": row["stats"][0] / row["stats"][1],
            "native": times["original_default"]["median_ms"],
            "sparse": times["blasst_sparse"]["median_ms"],
        }
        if profile is not None:
            phase = row["phase"]
            launches = profile["phases"][phase]
            sparse = launches[phase + "/blasst_sparse"]
            result[phase].update(
                registers=sparse["registers_per_thread"],
                native_registers=launches[phase + "/original"]["registers_per_thread"],
                local_bytes=sparse["local_bytes_per_thread"],
            )
    return result


def matched(kernel, model=None, profile=None):
    layers = kernel["layers"]
    if [row["layer"] for row in layers] != list(range(36)):
        raise ValueError("Incomplete layer sweep")
    result = {}
    for arm in ("blasst", "ours"):
        stats = [row["timing"][arm]["stats"] for row in layers]
        result[arm] = {
            "skip": sum(x[0] for x in stats) / sum(x[1] for x in stats),
            "per_layer_skip": [x[0] / x[1] for x in stats],
        }
        if model is not None:
            model_layers = model["arms"][arm]["per_layer"]
            if [row["layer"] for row in model_layers] != list(range(36)):
                raise ValueError(f"Incomplete model layers for {arm}")
            for i, row in enumerate(model_layers):
                if stats[i] != row["stats"]:
                    raise ValueError(f"Replay differs from {arm} model in layer {i}")
            errors = (
                model["native_dense_errors"][arm]
                if model.get("fixed_thresholds")
                else model["arms"][arm]["error_vs_dense"]
            )
            result[arm]["error"] = errors["relative_l2"]
    if model is not None:
        result["step_ms"] = {
            arm: statistics.median(row["samples_ms"]) for arm, row in model["arms"].items()
        }
    result["cold_ms"] = {
        arm: sum(row["timing"][arm]["median_ms"] for row in layers)
        for arm in ("blasst", "ours", "ours_with_front")
    }
    result["ctas"] = [r["matched_ctas"] for r in layers]
    if profile is not None:
        if [r["layer"] for r in profile["comparison"]] != list(range(36)):
            raise ValueError("Incomplete Nsight profile")
        for arm in ("blasst", "ours"):
            result[arm]["core_ms"] = [r[f"{arm}_core_ms"] for r in profile["comparison"]]
    return result


def calibration(verification):
    result = {}
    for arm in ("blasst", "ours"):
        rows = verification["calibration_prompts"]
        if len(rows) != 10:
            raise ValueError("Expected ten GSM8K calibration prompts")
        result[arm] = {
            "mean_l2": statistics.mean(r["error_vs_dense"][arm]["relative_l2"] for r in rows),
            "shakespeare_l2": verification["heldout"]["error_vs_dense"][arm]["relative_l2"],
            "skip": verification["summary"][arm]["frozen_full_forward_skip_rate"],
            "shakespeare_skip": verification["summary"][arm]["heldout_skip_rate"],
        }
    return result


def pilot(root):
    replay = load(root / "pilot50/our_actual_pruning.json")
    if not replay["generated_tokens_exactly_match_timed_run"] or replay["used_for_speed_measurement"]:
        raise ValueError("Invalid pruning replay")
    result = {
        "pruning": [{k: row[k] for k in ("active_counts", "all_counts")} for row in replay["per_layer"]]
    }
    for name in ("pilot75", "pilot50"):
        summary = load(root / name / "complete.json")
        result[name] = {}
        for arm in ("dense", "blasst", "ours"):
            row = summary[arm]
            result[name][arm] = {
                "rouge": row["rougeL"],
                "ms": row["decode_ms_per_step"],
                "steps": row["decode_steps"],
                "seconds": row["decode_seconds"],
                "total": row["prefill_seconds"] + row["decode_seconds"],
                "truncated": sum(row["truncated"]),
            }
    if replay["stats_perf_bitwise_equal_calls"] != 36 * result["pilot50"]["ours"]["steps"]:
        raise ValueError("Incomplete replay")
    return result


def aggregate(rows):
    scores = [s for row in rows for s in row["per_example_rougeL"][: row["valid_rows"]]]
    seconds = sum(row["decode_seconds"] for row in rows)
    steps = sum(row["decode_steps"] for row in rows)
    return {
        "examples": len(scores),
        "rouge": statistics.mean(scores),
        "heldout": statistics.mean(scores[8:]),
        "steps": steps,
        "seconds": seconds,
        "ms": 1000 * seconds / steps,
        "total": sum(row["end_to_end_seconds"] for row in rows),
        "truncated": sum(row["valid_truncated"] for row in rows),
    }


def full(root, gpu_count):
    streams = ["blasst", "ours"] + [f"dense_gpu{g}" for g in range(gpu_count)]
    rows = {s: [] for s in streams}
    points = []
    seen = set()
    for i in range(45):
        batch = load(root / "batches" / f"{i:04d}.json")
        n = batch["valid_rows"]
        prompts = batch["prompts"][:n]
        seen.update(p["source_index"] for p in prompts)
        point = {"tokens": statistics.mean(p["input_tokens"] for p in prompts)}
        for stream in streams:
            folder = root / stream / f"batch_{i:04d}"
            if load(folder / "complete.json")["source_indices"] != [p["source_index"] for p in prompts]:
                raise ValueError(f"Wrong documents in {folder}")
            arm = "dense" if stream.startswith("dense") else stream
            row = load(folder / f"{arm}.json")
            if row["valid_rows"] != n or len(row["per_example_rougeL"]) < n:
                raise ValueError(f"Incorrect number of scored rows in {folder}")
            point[stream] = 1000 * row["decode_seconds"] / row["decode_steps"]
            rows[stream].append(row)
        points.append(point)
    if len(seen) != 358:
        raise ValueError(f"Expected 358 unique reports, got {len(seen)}")
    totals = {name: aggregate(items) for name, items in rows.items()}
    if any(t["examples"] != 358 for t in totals.values()):
        raise ValueError("Incomplete GovReport stream")
    return {"streams": totals, "points": points, "ours_gpu": gpu_count - 1}


def tables(summary):
    lines = ["# Fronting measurements", "", summary["source"], ""]

    def table(title, columns, rows):
        lines.extend(
            [f"## {title}", "", columns, " | ".join(["---"] * len(columns.split("|"))), *rows, ""]
        )

    if "diagnostics" in summary:
        lines.extend(["Figure 2 uses the dense Qwen3-4B traces in `diagnostics/`.", ""])
    if "table1" in summary:
        table(
            "Table 1 · Synthetic FA2",
            "Phase | Batch | KV | Skip | Native ms | Sparse ms | Speedup | Regs/thread (native) | Local B/thread",
            [
                f"{name} | {r['batch']} | {r['kv']} | {r['skip']:.2%} | {r['native']:.4f} | {r['sparse']:.4f} | {r['native'] / r['sparse']:.4f}× | "
                + (
                    f"{r['registers']} ({r['native_registers']}) | {r['local_bytes']}"
                    if "registers" in r
                    else "— | —"
                )
                for name, r in summary["table1"].items()
            ],
        )
    rows = []
    for case in ("c1", "c2", "c4"):
        if case not in summary:
            continue
        m = summary[case]
        b, o, c = m["blasst"], m["ours"], m["cold_ms"]
        core = f"{sum(b['core_ms']) / sum(o['core_ms']):.4f}×" if "core_ms" in b else "—"
        step = (
            " / ".join(f"{m['step_ms'][arm]:.4f}" for arm in ("dense", "blasst", "ours"))
            if "step_ms" in m
            else "—"
        )
        error = f"{b['error']:.4f} / {o['error']:.4f}" if "error" in b else "—"
        rows.append(
            f"{case.upper()} | {b['skip']:.2%} / {o['skip']:.2%} | {core} | {c['blasst'] / c['ours']:.4f}× | {c['blasst'] / c['ours_with_front']:.4f}× | {step} | {error}"
        )
    if rows:
        table(
            "Table 2 · Forced step 2",
            "Case | Skip B / F | Warm | Cold | Cold + reorder | Step ms D / B / F | Logits L2 B / F",
            rows,
        )
        lines.extend(
            [
                "D = dense decode, B = BLASST, F = Fronting. Speedups divide B time by F time. C4 uses native dense logits and fixed-4096 dense timing. A dash means unmeasured.",
                "",
            ]
        )
    if "c3" in summary:
        table(
            "C3 · Frozen decode thresholds",
            "Method | GSM8K skip | Shakespeare skip | GSM8K mean L2 | Shakespeare L2",
            [
                f"{a} | {r['skip']:.2%} | {r['shakespeare_skip']:.2%} | {r['mean_l2']:.4f} | {r['shakespeare_l2']:.4f}"
                for a, r in summary["c3"].items()
            ],
        )
    if "pilot" in summary:
        p = summary["pilot"]
        runs = [("pilot75", p["pilot75"]), ("pilot50", p["pilot50"])]
        if "full" in summary:
            runs.append(("358 reports", summary["full"]["streams"]))
        rows = []
        for name, streams in runs:
            for arm, r in streams.items():
                held = f"{r['heldout']:.4f}" if "heldout" in r else "—"
                change = "—"
                if arm in ("blasst", "ours"):
                    if "dense" in streams:
                        dense = streams["dense"]
                    else:
                        slot = 0 if arm == "blasst" else summary["full"]["ours_gpu"]
                        dense = streams[f"dense_gpu{slot}"]
                    change = f"{r['ms'] / dense['ms'] - 1:+.2%}"
                rows.append(
                    f"{name} | {arm} | {r['rouge']:.4f} | {held} | {r['ms']:.4f} | {change} | {r['steps']} | {r['seconds']:.3f} | {r['total']:.3f} | {r['truncated']}"
                )
        table(
            "Table 3 · GovReport",
            "Set | Arm | ROUGE-L | Held-out | ms/step | vs paired dense | Steps | Decode s | Prefill + decode s | Truncated",
            rows,
        )
        counts = [x["active_counts"] for x in p["pruning"]]
        lines.extend(
            [
                f"Fronting active tile skip on the eight-report /4 replay was {sum(x[0] for x in counts) / sum(x[1] for x in counts):.4%}.",
                "",
            ]
        )
        if "full" in summary:
            full_run = summary["full"]
            for arm, gpu in (("blasst", 0), ("ours", full_run["ours_gpu"])):
                r = full_run["streams"][arm]
                d = full_run["streams"][f"dense_gpu{gpu}"]
                lines.append(
                    f"- {arm} vs dense on GPU {gpu} · {r['ms'] / d['ms'] - 1:+.2%} per step, {r['total'] - d['total']:+.3f} s total"
                )
    return "\n".join(lines) + "\n"
