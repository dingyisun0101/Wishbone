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
        if r.get("devices") is not None:
            for device in r["devices"]:
                if device["peak_bytes"] > device["capacity_bytes"]:
                    raise ValueError("device capacity exceeded")
            end = [s["payload_after_drop_bytes"] for s in samples]
            report[-1].update(
                device_peak_bytes=sum(g["peak_bytes"] for g in r["devices"]),
                peak_live_after_step=max(s["payload_live_bytes"] for s in samples),
                retained_first=end[0], retained_last=end[-1],
                retained_min_after_first=min(end[1:]), retained_max_after_first=max(end[1:]),
                memory_wait_max_ns=max(s["operations"]["memory_wait_ns"] for s in samples),
                layout_output_max_bytes=max(s["operations"]["layout_output_bytes"] for s in samples),
            )
    save(directory / "stability.csv", report)
    for name in STEPS:
        subset = [r for r in report if r["case"] == name]
        print(name, "layout changes", max(r["layout_changes_max"] for r in subset),
              "payload", *(r["peak_payload_bytes"] for r in subset))


def coverage(d):
    with (d / "profiles.csv").open() as stream:
        profiles = list(csv.DictReader(stream))
    grouped = {}
    for row in profiles:
        key = (row["case"], row["size"])
        if int(row["samples"]) != 44:
            raise ValueError(f"missing samples for {key}")
        grouped.setdefault(key, set()).add(row["backend"])
    result = []
    for (case, size), records in grouped.items():
        if not {"fixed", "direct", "automatic"} <= records:
            raise ValueError("incomplete matched controls")
        independent = records - {"cpu", "gpu", "automatic", "direct", "fixed"}
        limitation = "host graph query only" if case == "graph" else ""
        if case == "checkpoint":
            limitation = ("dense positional F64 checkpoint only" if independent
                          else "no independent implementation of the complete protocol")
        result.append(dict(case=case, size=size, cpu="checked", automatic="checked",
                           gpu="checked" if "gpu" in records else "unverified",
                           independent=" ".join(sorted(independent)) or "unverified",
                           limitation=limitation))
    if len(result) != len(STEPS)*3:
        raise ValueError("incomplete support table")
    save(d / "support.csv", result)


def breakdown(directory, studies=("checkpoint", "moving")):
    for study in studies:
        rows = []
        with (directory / (study+".csv")).open() as stream:
            samples = list(csv.DictReader(stream))
        if study == "moving":
            groups = {(s["n"], s["operation"]) for s in samples}
            if len(groups) != 16:
                raise ValueError("incomplete spatial study")
            for n, operation in sorted(groups):
                selected = [s for s in samples if s["n"] == n and s["operation"] == operation]
                blocks = []
                for reverse in ("false", "true"):
                    part = [s for s in selected if s["reverse"] == reverse]
                    if [int(s["step"]) for s in part] != list(range(12)):
                        raise ValueError("missing update")
                    blocks.append([int(s["ns"])/1000 for s in part[1:]])
                rows.append(dict(n=n, operation=operation, median_us=median(sum(blocks, [])),
                                 forward_us=median(blocks[0]), reverse_us=median(blocks[1])))
        else:
            for n in ("13", "8195", "262147"):
                for mode in ("shared", "supplied"):
                    part = [s for s in samples if s["n"] == n and s["mode"] == mode]
                    if [int(s["sample"]) for s in part] != list(range(12)):
                        raise ValueError("missing checkpoint sample")
                    row = dict(n=n, mode=mode)
                    for phase in ("capture", "supply", "verify", "rebuild", "update"):
                        row[phase+"_us"] = median(int(s[phase+"_ns"]) for s in part[1:])/1000
                    for path in ("shares_input", "shares_import"):
                        row[path] = sum(s[path] == "true" for s in part)
                    rows.append(row)
        save(directory / (study+"-summary.csv"), rows)


def repeat_replay(directory):
    """Report all four blocks, preserving both orders and slower trials."""
    groups = {}
    for b in range(4):
        path = directory / f"block-{b}"
        replay(path)
        with (path / "timings.csv").open() as f:
            for row in csv.DictReader(f):
                if row["operation"] in ("ring", "stochastic"):
                    key = (row["operation"], row["run"])
                    groups.setdefault(key, []).append(float(row["recurring_us"]))
    rows = []
    for operation in ("ring", "stochastic"):
        for name in ("reference", "replay-1", "replay-6", "replay-12"):
            v = groups[operation, name]
            if len(v) != 4:
                raise ValueError("incomplete replay block")
            rows.append(dict(operation=operation, run=name, median_us=median(v),
                             entries_per_second=8193e6/median(v),
                             **{f"block_{i}_us": t for i,t in enumerate(v)}))
    save(directory / "repeats.csv", rows)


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
    coverage(after)
    comparison(before, after)
    steady(after / "stability.jsonl.gz", after)
    if (after / "replacement").is_dir():
        replay(after / "replacement")
