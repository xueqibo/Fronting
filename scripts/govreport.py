"""GovReport inputs and matched, isolated batch execution."""

import hashlib
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor

from scripts.metrics import write
from scripts.models import assets, load_tokenizer

BATCH = 8
INSTRUCTION = (
    "Write a comprehensive summary of the following government report in approximately 500 to 600 words. "
    "Cover its main findings, conclusions, and recommendations. Output only the summary.\n\nReport:\n"
)


def reports():
    import pyarrow.parquet as pq
    from huggingface_hub import hf_hub_download

    cfg = assets("4b")
    source = hf_hub_download(
        repo_id=cfg["dataset_id"],
        repo_type="dataset",
        revision=cfg["dataset_revision"],
        filename="document/test-00000-of-00001.parquet",
    )
    reports = pq.read_table(source, columns=["report", "summary"])
    if reports.num_rows != cfg["dataset_examples"]:
        raise ValueError(f"Unexpected GovReport test size {reports.num_rows}")
    return reports


def prepare(root, pilot_only):
    tok = load_tokenizer("4b")
    selected = []
    for i, row in enumerate(reports().to_pylist()):
        ids = tok.apply_chat_template(
            [{"role": "user", "content": INSTRUCTION + row["report"]}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        ref = tok(row["summary"], add_special_tokens=False).input_ids
        if 8192 <= len(ids) <= 15360 and len(ref) >= 512:
            selected.append(
                {
                    "source_index": i,
                    "input_ids": ids,
                    "input_tokens": len(ids),
                    "reference": row["summary"],
                    "reference_tokens": len(ref),
                    "report_sha256": hashlib.sha256(row["report"].encode()).hexdigest(),
                }
            )
        if pilot_only and len(selected) == BATCH:
            break
    expected = BATCH if pilot_only else 358
    if len(selected) != expected:
        raise ValueError(
            f"Expected {expected} eligible reports, found {len(selected)}. Check tokenizer revision."
        )
    write(root / "pilot.json", selected[:BATCH])
    if not pilot_only:
        for index, start in enumerate(range(0, len(selected), BATCH)):
            rows = selected[start : start + BATCH]
            valid = len(rows)
            rows.extend(dict(rows[-1], unscored_padding_row=True) for _ in range(BATCH - valid))
            write(
                root / "batches" / f"{index:04d}.json",
                {"batch_id": index, "valid_rows": valid, "prompts": rows},
            )
    return (len(selected) + BATCH - 1) // BATCH


def gpu_ids(count):
    import torch

    if torch.cuda.device_count() < count:
        raise RuntimeError(f"Requested {count} visible GPUs, got {torch.cuda.device_count()}")
    visible = os.environ.get("CUDA_VISIBLE_DEVICES")
    return visible.split(",")[:count] if visible else [str(i) for i in range(count)]


def run_batch(root, stream, gpu, device, index):
    arm = "dense" if stream.startswith("dense") else stream
    directory = root / stream / f"batch_{index:04d}"
    directory.mkdir(parents=True, exist_ok=True)
    log = directory / "worker.log"
    print(f"{stream} GPU {gpu} batch {index + 1}", flush=True)
    with log.open("w") as output:
        proc = subprocess.run(
            [
                sys.executable,
                "-m",
                "scripts.govreport4b_full_worker",
                "--run-root",
                str(root),
                "--arm",
                arm,
                "--batch-id",
                str(index),
                "--gpu",
                str(gpu),
            ],
            env=dict(os.environ, CUDA_VISIBLE_DEVICES=device),
            check=False,
            stdout=output,
            stderr=subprocess.STDOUT,
        )
    if proc.returncode or not (directory / "complete.json").is_file():
        raise RuntimeError(f"{stream} batch {index} failed. See {log}")


def run_full(root, devices, batches):
    # In the paired run both cards finish their sparse batches before starting dense.
    if len(devices) == 1:
        for stream in ("blasst", "ours", "dense_gpu0"):
            for index in range(batches):
                run_batch(root, stream, 0, devices[0], index)
        return
    with ThreadPoolExecutor(max_workers=2) as pool:
        for phase in (("blasst", "ours"), ("dense_gpu0", "dense_gpu1")):
            for index in range(batches):
                jobs = [
                    pool.submit(run_batch, root, stream, gpu, devices[gpu], index)
                    for gpu, stream in enumerate(phase)
                ]
                for job in jobs:
                    job.result()
