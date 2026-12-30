"""Rebuild combined.csv from the four observation archives using only Python."""

import csv
import gzip
import json
from pathlib import Path
from statistics import median
import sys


HERE = Path(__file__).resolve().parent
ARCHIVES = ("samples", "worker-samples", "cpu-samples", "automatic-samples")


def read_observations():
    records = {}
    dimensions = {}
    for archive in ARCHIVES:
        with gzip.open(HERE / (archive + ".jsonl.gz"), "rt") as source:
            for line in source:
                run = json.loads(line)
                case = run["case"].lower()
                workers = run["workers"]
                if "openblas" in run:
                    backend = "openblas"
                    if workers != run["openblas"]["num_threads"]:
                        raise ValueError("OpenBLAS thread count mismatch")
                else:
                    backend = run["arguments"][3]
                mode = run.get("collection", "disabled").lower()
                key = (case, workers, backend, mode)
                workload = (run["revision"], run["steps"], run["size"].lower())
                if key in records or dimensions.setdefault(case, workload) != workload:
                    raise ValueError(f"Duplicate profile or incompatible workload for {key}")
                times = [sample["recurring_ns"] for sample in run["samples"]]
                if (len(times) != 21 or min(times) <= 0
                        or median(times) != run["median_recurring_ns"]):
                    raise ValueError(f"Inconsistent observations for {key}")
                records[key] = median(times) / run["steps"] / 1000
    if len(records) != 133 or len(dimensions) != 8:
        raise ValueError("Incomplete campaign")
    return dimensions, records


def main():
    cases, records = read_observations()
    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(["case", "automatic_us", "fastest_profile", "workers", "fastest_us", "ratio"])
    for case in cases:
        automatic = records[case, 12, "automatic", "summary"]
        best, profile, workers = min(
            (time, backend, count)
            for (name, count, backend, mode), time in records.items()
            if name == case and mode == "disabled" and count <= 12
        )
        out.writerow([case, round(automatic, 4), profile, workers,
                      round(best, 4), round(automatic / best, 4)])


if __name__ == "__main__":
    main()
