"""Verify a complete campaign transcript and report per-case observations.

No averaging across workloads. The spread between process medians is
descriptive and does not support a release confidence claim.
"""
import argparse
import csv
import gzip
import json
import math
from collections import defaultdict
from pathlib import Path
from statistics import median

from campaign import matches_mode


def read(path):
    if path.suffix == ".gz":
        return gzip.open(path, "rt", encoding="utf-8")
    return path.open(encoding="utf-8")


def save(path, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def summarize(raw, manifest, directory):
    with read(raw) as stream:
        rows = [json.loads(line) for line in stream]
    with read(manifest) as stream:
        schedule = json.load(stream)
    if [[r["block"], r["arguments"]] for r in rows] != schedule:
        raise ValueError("missing, repeated or reordered run")
    blocks = {block for block, _ in schedule}
    samples = defaultdict(list)
    seen = set()
    definitions = {}
    failures = []
    for row in rows:
        _, case, size, backend, workers, steps, count, stats = row["arguments"]
        if "error" in row:
            failures.append(row)
            continue
        key = (case, size, backend, workers, stats)
        unique = (row["block"], key)
        if unique in seen:
            raise ValueError(f"duplicate {unique}")
        seen.add(unique)
        spec = (row["shape"], row["dtype"], steps, count)
        times = [s["recurring_ns"] for s in row["samples"]]
        if (spec != definitions.setdefault((case, size), spec)
                or row["steps"] != int(steps) or len(times) != int(count)
                or not all(t > 0 for t in times)
                or median(times) != row["median_recurring_ns"]
                or row["case"].lower() != case or row["size"].lower() != size
                or row["workers"] != int(workers)
                or not matches_mode(row, stats) or row["debug_assertions"]):
            raise ValueError(f"inconsistent {unique}")
        samples[key].append(row)
    profiles, comparisons = [], []
    grouped = defaultdict(dict)
    for (case, size, backend, workers, stats), records in samples.items():
        if len(records) != len(blocks):
            continue
        shape, dtype, steps, _ = definitions[case, size]
        steps = int(steps)
        flat = [s for record in records for s in record["samples"]]
        ops = [s["operations"] for s in flat if s["operations"] is not None]
        def observed(name):
            return median(s[name] for s in ops) / steps if ops else ""
        def micros(name):
            return median(s[name] for s in flat) / 1000
        times = [r["median_recurring_ns"] / (1000 * steps) for r in records]
        recurring = micros("recurring_ns") / steps
        profiles.append(dict(
            case=case, size=size, shape="x".join(map(str, shape)), dtype=dtype,
            backend=backend, workers=workers, collection=stats, steps=steps,
            samples=len(flat), setup_us=micros("setup_ns"), first_us=micros("first_ns"),
            runtime_init_us=median(r.get("runtime_init_ns",0) for r in records)/1000,
            entry_to_setup_us=median(r.get("entry_to_setup_ns",0) for r in records)/1000,
            peak_rss_bytes=max((r.get("peak_rss_bytes") or 0 for r in records)),
            audit_workers_max=max((r.get("audit") or {}).get("workers",0) for r in records),
            cold_first_us=median(r["samples"][0]["first_ns"] for r in records)/1000,
            recurring_us=recurring, steps_per_second=1e6/recurring,
            min_block_us=min(times), max_block_us=max(times),
            reserved_bytes_per_step=observed("reserved_bytes"),
            layout_changes_per_step=observed("layout_changes"),
            gpu_calls_per_step=observed("gpu"),
            upload_bytes_per_step=observed("upload_bytes"),
            download_bytes_per_step=observed("download_bytes"),
            peak_payload_bytes=max((r["wishbone_peak_payload_bytes"] or 0) for r in records) if backend in ("cpu","gpu","automatic","direct","fixed") else "",
        ))
        grouped[case, size][backend, workers, stats] = (recurring, times)
    for (case, size), group in grouped.items():
        auto = [v for k, v in group.items() if k[0]=="automatic" and k[2]=="summary"]
        refs = {k:v for k,v in group.items() if k[2]=="disabled" and k[0]!="direct"}
        if len(auto)!=1 or not refs:
            continue
        fastest = min(refs, key=lambda k: refs[k][0])
        direct = [k for k in refs if k[0] not in ("cpu","gpu","fixed")]
        baseline = min(direct, key=lambda k:refs[k][0]) if direct else None
        t, per_block = auto[0]
        ref, other = refs[fastest]
        ratios = [a/b for a,b in zip(per_block,other,strict=True)]
        # Median preparation and first validated call, with no assumption
        # about runtime startup outside the timed driver. Break-even counts
        # only completed recurring steps after the first result.
        def startup(key):
            data = samples[case, size, *key]
            return median(s["setup_ns"] + s["first_ns"]
                          for r in data for s in r["samples"]) / 1000
        cold = startup(next(k for k in group if k[0] == "automatic" and k[2] == "summary")) - startup(fastest)
        saving = ref - t
        comparisons.append(dict(
            case=case, size=size, automatic_us=t, fastest=fastest[0],
            workers=fastest[1], fastest_us=ref, ratio=t/ref,
            extra_setup_and_first_us=cold,
            recovery_steps=0 if cold <= 0 else math.ceil(cold/saving) if saving > 0 else "never",
            min_block_ratio=min(ratios), max_block_ratio=max(ratios),
            direct=baseline[0] if baseline else "",
            direct_workers=baseline[1] if baseline else "",
            direct_us=refs[baseline][0] if baseline else "",
            ratio_to_direct=t/refs[baseline][0] if baseline else "",
        ))
    directory.mkdir(parents=True, exist_ok=True)
    save(directory/"profiles.csv", profiles)
    save(directory/"comparisons.csv",comparisons)
    print(len(rows),"runs,",len(profiles),"profiles,",len(comparisons),"comparisons")
    if failures:
        raise SystemExit(f"{len(failures)} failures in raw transcript")


if __name__=="__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("raw","manifest","directory"):
        parser.add_argument(name,type=Path)
    args = parser.parse_args()
    summarize(args.raw,args.manifest,args.directory)
