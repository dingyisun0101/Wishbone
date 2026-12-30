"""Validate and summarize the complete local operations campaign."""
import csv
import gzip
import json
import statistics
import sys
from pathlib import Path

here = Path(__file__).resolve().parent
writer = csv.writer(sys.stdout, lineterminator="\n")
writer.writerow(["case", "placement", "workers", "stats", "setup_us", "cold_first_us",
                 "median_first_us", "step_us", "p25_us", "p75_us", "gpu_calls",
                 "reserved_bytes", "uploaded_bytes", "downloaded_bytes"])
seen = set()
with gzip.open(here / "samples.jsonl.gz", "rt") as source:
    for line in source:
        run = json.loads(line)
        case = run["case"].lower()
        mode = run["collection"].lower()
        placement = run["arguments"][3]
        key = (case, placement, run["workers"], mode)
        n = run["steps"]
        samples = run["samples"]
        times = [s["recurring_ns"] for s in samples]
        if (key in seen or not run["revision"].startswith(here.name)
                or run["shape"] != ([1048579] if case == "sum" else [131075])
                or run["debug_assertions"] or n != (101 if case == "sum" else 401)
                or len(times) != 21 or min(times) <= 0
                or statistics.median(times) != run["median_recurring_ns"]):
            raise ValueError(key)
        seen.add(key)
        q = statistics.quantiles(times, n=4, method="inclusive")
        setup = statistics.median(s["setup_ns"] for s in samples)
        first = statistics.median(s["first_ns"] for s in samples)
        counters = [""] * 4
        if mode == "summary":
            ops = [s["operations"] for s in samples]
            for op in ops:
                if op["calls"] != (3 if case == "field" else 1) * n:
                    raise ValueError((key, op))
                if placement == "gpu" and op["gpu"] != (2 if case == "field" else 1) * n:
                    raise ValueError((key, op))
            counters = [statistics.median(op[k] for op in ops) / n for k in
                        ("gpu", "reserved_bytes", "upload_bytes", "download_bytes")]
        writer.writerow([*key, setup / 1000, samples[0]["first_ns"] / 1000, first / 1000,
                         *(round(ns / n / 1000, 3) for ns in [q[1], q[0], q[2]]), *counters])
if len(seen) != 43:
    raise ValueError(f"Expected 43 distinct profiles, received {len(seen)}")
