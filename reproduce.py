#!/usr/bin/env python3
"""Fronting experiment entry point. Each invocation owns one fresh output directory."""

import argparse
import os
import shutil
import subprocess
import sys
from datetime import datetime
from pathlib import Path

from scripts import govreport, metrics
from scripts.models import HEADER, ROOT

STAGES = (
    "figures",
    "diagnostics",
    "smoke",
    "verify",
    "memcheck",
    "table1",
    "c1",
    "c2",
    "c3",
    "c4",
    "qwen8b",
    "pilot",
    "govreport",
    "all",
)
FROZEN = ROOT / "configs/calibration10_gsm8k16k.json"


def run(folder, module, *args, prefix=()):
    command = [*prefix, sys.executable, "-m", module, *map(str, args)]
    print(f"[{folder.name}] {' '.join(command)}", flush=True)
    subprocess.run(command, cwd=folder, check=True)


def profile(folder, name, module, *args):
    run(
        folder,
        module,
        *args,
        prefix=(
            "nsys",
            "profile",
            "--trace=cuda,nvtx",
            "--sample=none",
            "--cpuctxsw=none",
            "--capture-range=cudaProfilerApi",
            "--capture-range-end=stop",
            "-o",
            name,
        ),
    )
    subprocess.run(
        ["nsys", "export", "--type=sqlite", "--output", name + ".sqlite", name + ".nsys-rep"],
        cwd=folder,
        check=True,
    )


def table1(folder, collect):
    run(
        folder,
        "scripts.benchmark",
        "--decode-batch-size",
        "128",
        "--decode-lengths",
        "16384",
        "--prefill-batch-size",
        "1",
        "--prefill-lengths",
        "65536",
        "--output",
        "kernel.json",
    )
    if collect:
        for phase in ("decode", "prefill"):
            profile(
                folder,
                "profile_" + phase,
                "scripts.profile_attention",
                "--results",
                "kernel.json",
                "--phase",
                phase,
            )
        run(
            folder,
            "scripts.summarize_profile",
            "--prefix",
            "profile",
            "--results",
            "kernel.json",
            "--output",
            "profile.json",
        )
    return metrics.microbenchmark(
        metrics.load(folder / "kernel.json"), metrics.load(folder / "profile.json") if collect else None
    )


def fifth(source):
    cfg = metrics.load(source)
    params = cfg["params"]
    for i, base in params["blasst"].items():
        params["ours"][i] = {
            "lambda": base["lambda"] / 5,
            "splits": base["splits"],
            "split_size": base["split_size"],
            "prefix_tiles": params["ours"][i]["prefix_tiles"],
        }
    return {
        "params": params,
        "kernel_sha256": cfg["kernel_sha256"],
        "rule": "second decode BLASST lambda / 5",
        "calibration": source.name,
    }


def qwen(folder, case, collect, calibration):
    if case == "c3":
        for stage in ("capture", "fit", "verify"):
            run(folder, "scripts.calibrate_ten_prompts", "--stage", stage)
        return metrics.calibration(metrics.load(folder / "verification.json"))
    # For C1 the model pass produces the original 16-split branch inputs only.
    trace = "our_decode2" if case == "c1" else case
    model = ["--output", "model.json", "--trace-prefix", trace]
    replay = ["--trace-prefix", trace, "--no-original"]
    if case == "c2":
        model.extend(["--our-target", ".80", "--matched-cta-config", ROOT / "configs/matched_cta.json"])
        replay.extend(["--our-target", ".80"])
    elif case == "c4":
        metrics.write(folder / "thresholds.json", fifth(calibration))
        model.extend(["--fixed-thresholds", "thresholds.json"])
        replay.extend(["--fixed-trace-thresholds", "--use-trace-plans"])
    run(folder, "scripts.compare_our_method", *model)
    run(folder, "scripts.benchmark_matched_cta", *replay, "--output", "kernel.json")
    warm = None
    if collect:
        profile(
            folder,
            "profile",
            "scripts.benchmark_matched_cta",
            *replay,
            "--profile",
            "--output",
            "launches.json",
        )
        run(
            folder,
            "scripts.summarize_our_profile",
            "--sqlite",
            "profile.sqlite",
            "--output",
            "profile.json",
        )
        warm = metrics.load(folder / "profile.json")
    return metrics.matched(
        metrics.load(folder / "kernel.json"),
        None if case == "c1" else metrics.load(folder / "model.json"),
        warm,
    )


def summarize(root, summary):
    metrics.write(root / "summary.json", summary)
    report = metrics.tables(summary)
    (root / "tables.md").write_text(report)
    print(report)
    if (
        summary["origin"] == "reference"
        or "diagnostics" in summary
        or "full" in summary
        or "core_ms" in summary.get("c4", {}).get("ours", {})
    ):
        run(root, "scripts.generate_figures")


def execute(root, args):
    if args.stage == "figures":
        summarize(root, metrics.load(ROOT / "reference/summary.json"))
        return
    if not HEADER.is_file():
        raise SystemExit("Missing patched FlashInfer. Run ./setup.sh from a Linux CUDA environment.")
    import torch

    if not torch.cuda.is_available():
        raise SystemExit("This stage requires a CUDA GPU. Use 'figures' to plot archived measurements.")
    devices = govreport.gpu_ids(2 if args.two_gpus else 1)
    # Use only the devices granted by the scheduler, including UUID-based allocations.
    os.environ["CUDA_VISIBLE_DEVICES"] = devices[0]
    summary = {
        "origin": "measured",
        "source": f"New run on {torch.cuda.get_device_name(0)} with PyTorch {torch.__version__}.",
    }
    stages = {
        "qwen8b": ("c1", "c2", "c3", "c4"),
        "all": ("verify", "table1", "diagnostics", "c1", "c2", "c3", "c4", "govreport"),
    }.get(args.stage, (args.stage,))
    calibration = FROZEN
    for stage in stages:
        folder = root / stage
        folder.mkdir()
        if stage == "smoke":
            run(folder, "tests.smoke_our_sanitizer")
        elif stage in ("verify", "memcheck"):
            prefix = (
                ("compute-sanitizer", "--tool", "memcheck", "--error-exitcode", "1")
                if stage == "memcheck"
                else ()
            )
            for suite in ("our_method", "our_triton", "batch_decode", "batch_model"):
                run(folder, "tests.validate_" + suite, prefix=prefix)
        elif stage == "diagnostics":
            run(folder, "scripts.diagnostics")
            summary["diagnostics"] = folder.name
        elif stage == "table1":
            summary[stage] = table1(folder, args.profile)
        elif stage in ("c1", "c2", "c3", "c4"):
            summary[stage] = qwen(folder, stage, args.profile, calibration)
            if stage == "c3":
                calibration = folder / "calibration.json"
        elif stage in ("pilot", "govreport"):
            batches = govreport.prepare(folder, stage == "pilot")
            for target, divisor in ((75, 5), (50, 4)):
                replay = ["--measure-pruning"] if target == 50 else []
                run(
                    folder,
                    "scripts.govreport4b_batch8",
                    "--prompt-file",
                    "pilot.json",
                    "--run-dir",
                    f"pilot{target}",
                    "--blasst-target",
                    target / 100,
                    "--our-divisor",
                    divisor,
                    *replay,
                )
            summary["pilot"] = metrics.pilot(folder)
            if stage == "govreport":
                govreport.run_full(folder, devices, batches)
                summary["full"] = metrics.full(folder, len(devices))
    if args.stage not in ("verify", "smoke", "memcheck"):
        summarize(root, summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=STAGES)
    parser.add_argument(
        "--output", type=Path, help="New output directory. Default runs/<timestamp>-<stage>"
    )
    parser.add_argument(
        "--two-gpus", action="store_true", help="Pair the two GovReport arms on separate visible GPUs"
    )
    parser.add_argument(
        "--profile", action="store_true", help="Capture warm attention timings via Nsight Systems"
    )
    args = parser.parse_args()
    if args.profile and args.stage not in ("table1", "c1", "c2", "c4", "qwen8b", "all"):
        parser.error("--profile requires a kernel benchmark stage")
    if args.two_gpus and args.stage not in ("govreport", "all"):
        parser.error("--two-gpus applies to the full GovReport run")
    if not __debug__ or os.getenv("PYTHONOPTIMIZE"):
        parser.error("Run with Python assertions enabled")
    if args.profile and not shutil.which("nsys"):
        parser.error("--profile requires nsys on PATH")
    if args.stage == "memcheck" and not shutil.which("compute-sanitizer"):
        parser.error("memcheck requires compute-sanitizer on PATH")
    for key in ("QWEN3_4B_PATH", "QWEN3_8B_PATH"):
        if os.getenv(key):
            os.environ[key] = str(Path(os.environ[key]).expanduser().resolve())
    os.environ["PYTHONPATH"] = os.pathsep.join([str(ROOT), *filter(None, [os.getenv("PYTHONPATH")])])
    os.environ.setdefault("FLASHINFER_WORKSPACE_BASE", str(ROOT))
    os.environ.setdefault("MAX_JOBS", "4")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    os.environ.setdefault("OMP_NUM_THREADS", "8")
    root = (args.output or ROOT / "runs" / f"{datetime.now():%Y%m%d-%H%M%S-%f}-{args.stage}").resolve()
    if root.exists():
        parser.error(f"{root} already exists. Choose a new output directory.")
    root.mkdir(parents=True)
    print(f"Output directory: {root}", flush=True)
    execute(root, args)
    print(f"Completed {args.stage} in {root}")


if __name__ == "__main__":
    main()
