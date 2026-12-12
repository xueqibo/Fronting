"""Isolated frozen-threshold batch worker: comparison first, dense in phase two."""

import argparse
import json
import statistics
from pathlib import Path

import torch
from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

from scripts.govreport4b_batch8 import (
    Adapter,
    NHDCache,
    atomic_json,
    generate,
    prefill_batch,
    score_result,
)
from scripts.models import ROOT, load_model


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--run-root", required=True)
    p.add_argument("--batch-id", type=int, required=True)
    p.add_argument("--arm", choices=("blasst", "ours", "dense"), required=True)
    p.add_argument("--gpu", type=int, required=True)
    args = p.parse_args()
    root = Path(args.run_root)
    spec = json.loads((root / "batches" / f"{args.batch_id:04d}.json").read_text())
    prompts, n = spec["prompts"], spec["valid_rows"]
    assert len(prompts) == 8 and 1 <= n <= 8
    assert torch.cuda.device_count() == 1
    stream = f"dense_gpu{args.gpu}" if args.arm == "dense" else args.arm
    folder = root / stream / f"batch_{args.batch_id:04d}"
    folder.mkdir(parents=True, exist_ok=True)
    thresholds = json.loads((root / "pilot50/thresholds.json").read_text())
    assert thresholds["target"] == 0.5 and thresholds["our_divisor"] == 4
    params = {int(k): v for k, v in thresholds["per_layer"].items()}
    assert all(v["our_lambda"] == v["lambda"] / 4 for v in params.values())
    prefill = json.loads((ROOT / "configs/calibration10_gsm8k16k.json").read_text())["params"]["prefill"]
    torch.set_grad_enabled(False)
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(20261127)
    model, tok = load_model("4b")
    cache = NHDCache(36)
    adapter = Adapter(cache, prefill, our_divisor=4)
    ALL_ATTENTION_FUNCTIONS["sdpa"] = adapter
    snapshot, first_ids, prefill_seconds = prefill_batch(model, cache, prompts, log_rows=False)
    arm = args.arm
    row = score_result(
        generate(model, tok, cache, adapter, snapshot, first_ids, arm, params), tok, prompts
    )
    row["rougeL"] = statistics.mean(row["per_example_rougeL"][:n])
    row["valid_rows"] = n
    row["physical_batch_size"] = 8
    row["prefill_seconds"] = prefill_seconds
    row["end_to_end_seconds"] = prefill_seconds + row["decode_seconds"]
    row["useful_generated_tokens"] = sum(row["output_tokens"][:n])
    row["valid_truncated"] = sum(row["truncated"][:n])
    atomic_json(folder / f"{arm}.json", row)
    print(
        json.dumps(
            {
                "batch_id": args.batch_id,
                "stream": stream,
                "gpu_slot": args.gpu,
                "arm": arm,
                "valid_rows": n,
                "rougeL": row["rougeL"],
                "decode_seconds": row["decode_seconds"],
            }
        ),
        flush=True,
    )
    compact = {
        arm: {
            k: v for k, v in row.items() if k not in ("outputs", "generated_ids", "per_example_rougeL")
        }
    }
    atomic_json(
        folder / "complete.json",
        {
            "batch_id": args.batch_id,
            "stream": stream,
            "gpu_slot": args.gpu,
            "valid_rows": n,
            "source_indices": [x["source_index"] for x in prompts[:n]],
            "pruning_measurement": False,
            "thresholds_recalibrated": False,
            "arms": compact,
        },
    )


if __name__ == "__main__":
    main()
