"""Keep attention, merge, fronting and launch costs separate in Nsight output."""

import argparse
import collections
import json
import math
import sqlite3
import statistics
from pathlib import Path

p = argparse.ArgumentParser()
p.add_argument("--sqlite", default="profile_our_decode2.sqlite")
p.add_argument("--output", default="profile_our_decode2_summary.json")
args = p.parse_args()
db = sqlite3.connect(args.sqlite)
data = db.execute("""
select n.text,s.value,k.end-k.start,k.registersPerThread,k.staticSharedMemory,
       k.dynamicSharedMemory,k.localMemoryPerThread,r.end-r.start,
       k.gridX,k.gridY,k.gridZ,k.blockX,k.blockY,k.blockZ
from NVTX_EVENTS n
join CUPTI_ACTIVITY_KIND_RUNTIME r
  on r.globalTid=n.globalTid and r.start>=n.start and r.start<=n.end
join CUPTI_ACTIVITY_KIND_KERNEL k on k.correlationId=r.correlationId
join StringIds s on s.id=k.shortName
where n.text like 'decode2/%'
""").fetchall()
groups = collections.defaultdict(list)
for row in data:
    groups[row[:2]].append(row[2:])
result = {
    "profiler": "Nsight Systems CUDA/NVTX",
    "timing_scope": "warm profiling, separate from cold-L2 formal event timings",
    "ranges": {},
}
for (scope, kernel), values in sorted(groups.items()):
    result["ranges"].setdefault(scope, []).append(
        {
            "kernel": kernel,
            "count": len(values),
            "median_kernel_ms": statistics.median(v[0] for v in values) / 1e6,
            "registers_per_thread": values[0][1],
            "static_shared_bytes": values[0][2],
            "dynamic_shared_bytes": values[0][3],
            "local_bytes_per_thread": values[0][4],
            "median_launch_api_us": statistics.median(v[5] for v in values) / 1e3,
            "grid": values[0][6:9],
            "block": values[0][9:12],
        }
    )
layers = sorted({int(scope.split("layer")[-1]) for scope in result["ranges"]})
comparison = []
for layer in layers:
    b = result["ranges"][f"decode2/blasst/layer{layer}"]
    o = result["ranges"][f"decode2/ours/layer{layer}"]
    bc = next(v for v in b if "BatchPrefill" in v["kernel"])
    oc = next(v for v in o if v["kernel"] == "_decode")
    assert bc["count"] == oc["count"] == 20
    if (
        math.prod(bc["grid"]) != math.prod(oc["grid"])
        or math.prod(bc["block"]) != 128
        or math.prod(oc["block"]) != 128
    ):
        raise ValueError(f"Mismatched CTA geometry in layer {layer}")
    comparison.append(
        {
            "layer": layer,
            "blasst_core_ms": bc["median_kernel_ms"],
            "ours_core_ms": oc["median_kernel_ms"],
            "single_kernel_speedup": bc["median_kernel_ms"] / oc["median_kernel_ms"],
        }
    )
result["comparison"] = comparison
b, o = (sum(r[key] for r in comparison) for key in ("blasst_core_ms", "ours_core_ms"))
result["aggregate_single_kernel_speedup"] = b / o
result["min_layer_single_kernel_speedup"] = min(r["single_kernel_speedup"] for r in comparison)
Path(args.output).write_text(json.dumps(result, indent=2))
print(json.dumps({k: v for k, v in result.items() if k not in ("ranges", "comparison")}, indent=2))
