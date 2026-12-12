"""Extract NVTX-attributed CUDA timings and resources from Nsight SQLite."""

import argparse
import json
import sqlite3
import statistics
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--prefix", default="profile_block_final")
p.add_argument("--results", default="kernel_block_final.json")
p.add_argument("--output", default="profile_block_final_summary.json")
args = p.parse_args()
workloads = json.loads(Path(args.results).read_text())
summary = {
    "profiler": "Nsight Systems CUDA/NVTX",
    "hardware_counters_available": False,
    "timing_scope": "warm replay profiling; use benchmark JSON for cold-L2 timings",
    "phases": {},
}
for phase in ("decode", "prefill"):
    db = sqlite3.connect(args.prefix + "_" + phase + ".sqlite")
    data = db.execute(
        """
      select n.text,k.end-k.start,k.registersPerThread,
             k.staticSharedMemory,k.dynamicSharedMemory,k.localMemoryPerThread,r.end-r.start
      from NVTX_EVENTS n
      join CUPTI_ACTIVITY_KIND_RUNTIME r
        on r.globalTid=n.globalTid and r.start>=n.start and r.start<=n.end
      join CUPTI_ACTIVITY_KIND_KERNEL k on k.correlationId=r.correlationId
      where n.text like ?
    """,
        (phase + "/%",),
    ).fetchall()
    rows = {}
    for name in sorted({r[0] for r in data}):
        found = [r for r in data if r[0] == name]
        rows[name] = {
            "count": len(found),
            "median_kernel_ms": statistics.median(r[1] for r in found) / 1e6,
            "registers_per_thread": found[0][2],
            "static_shared_bytes": found[0][3],
            "dynamic_shared_bytes": found[0][4],
            "local_bytes_per_thread": found[0][5],
            "median_launch_api_us": statistics.median(r[6] for r in found) / 1e3,
        }
    assert len(rows) == 3 and all(r["count"] == 10 for r in rows.values()), rows
    summary["phases"][phase] = rows
    if phase == "decode":
        cfg = next(r for r in workloads if r["phase"] == phase)
        one_pool_bytes = cfg["batch"] * cfg["kv_len"] * cfg["hkv"] * cfg["head_dim"] * 2
        skip = cfg["whole_block_skip_fraction"]
        summary["decode_payload_model"] = {
            "description": "K read once; retained V read; excludes metadata, transactions, Q/O and cache effects",
            "native_kv_bytes": 2 * one_pool_bytes,
            "sparse_kv_bytes": (2 - skip) * one_pool_bytes,
            "constant_bandwidth_payload_speedup": 2 / (2 - skip),
            "native_payload_tb_s": 2
            * one_pool_bytes
            / (rows[phase + "/original"]["median_kernel_ms"] * 1e9),
            "sparse_payload_tb_s": (2 - skip)
            * one_pool_bytes
            / (rows[phase + "/blasst_sparse"]["median_kernel_ms"] * 1e9),
            "is_hardware_measurement": False,
        }
Path(args.output).write_text(json.dumps(summary, indent=2) + "\n")
print(json.dumps(summary, indent=2))
