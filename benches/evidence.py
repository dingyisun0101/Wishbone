"""Recompute the follow-up timing, placement and fixed-working-set tables."""
import csv
import json
from pathlib import Path
from statistics import median
import sys

from campaign import STEPS
from stability import STEPS as HORIZONS
from summarize import read, save


def cases(directory):
    with (directory / "matched.csv").open() as stream:
        rows = list(csv.DictReader(stream))
    if len(rows) != 3 * len(STEPS):
        raise ValueError("incomplete release campaign")
    return {(r["case"], r["size"]): r for r in rows}


def steady(raw, directory):
    with read(raw) as stream:
        rows = [json.loads(line) for line in stream]
    observed = [(r["case"].lower(), r["steps"]) for r in rows]
    if observed != [(c, h) for c in STEPS for h in HORIZONS]:
        raise ValueError("incomplete stability sweep")
    report = []
    for r in rows:
        n = r["steps"]
        samples = r["samples"]
        if len(samples) != 11 or r["profile"] != "Automatic":
            raise ValueError("stability control mismatch")
        report.append(dict(case=r["case"].lower(), steps=n,
                           median_us=median(s["recurring_ns"] for s in samples)/1000/n,
                           layout_changes_max=max(s["operations"]["layout_changes"] for s in samples),
                           gpu_calls=median(s["operations"]["gpu"] for s in samples),
                           upload_bytes=median(s["operations"]["upload_bytes"] for s in samples),
                           download_bytes=median(s["operations"]["download_bytes"] for s in samples),
                           peak_rss_bytes=r["peak_rss_bytes"],
                           peak_payload_bytes=r["wishbone_peak_payload_bytes"]))
    save(directory / "stability.csv", report)
    for name in STEPS:
        subset = [r for r in report if r["case"] == name]
        print(name, "layout changes", max(r["layout_changes_max"] for r in subset),
              "payload", *(r["peak_payload_bytes"] for r in subset))


def comparison(before, after):
    first = cases(before)
    second = cases(after)
    if set(first) != set(second):
        raise ValueError("case sets differ")
    rows = []
    for key, row in second.items():
        delta = dict(case=key[0], size=key[1])
        for name in ("overall", "dispatch", "collection"):
            delta[name + "_before"] = first[key][name]
            delta[name + "_after"] = row[name]
            delta[name + "_status"] = row[name + "_status"]
        rows.append(delta)
    save(after / "change.csv", rows)


def replay(d):
    timings = []
    for file in sorted(d.glob("*.csv")):
        if file.stem == "timings":
            continue
        grouped = {}
        with file.open() as stream:
            for source, operation, step, ns in csv.reader(stream):
                grouped.setdefault((source, operation), []).append((int(step), int(ns)))
        if not all(len([v for (_, k), v in grouped.items() if k == op and len(v) == 65]) == 1
                   for op in ("ring", "stochastic")):
            raise ValueError("missing trajectory")
        for (source, op), entries in grouped.items():
            if op in ("ring", "stochastic") and [i for i, _ in entries] != list(range(65)):
                raise ValueError("invalid step order")
            first = entries[0][1]
            # Report reconstruction separately from subsequent evolution.
            times = [ns for i, ns in entries[1:] if not (op == "stochastic" and i == 32)]
            timings.append(dict(run=file.stem, source=source, operation=op,
                                first_us=first/1000, recurring_samples=len(times),
                                recurring_us=median(times)/1000 if times else ""))
    save(d / "timings.csv", timings)


if __name__ == "__main__":
    before, after = map(Path, sys.argv[1:])
    comparison(before, after)
    steady(after / "stability.jsonl.gz", after)
    replay(after / "replacement")
