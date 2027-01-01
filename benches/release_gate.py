"""Replay the historical three-limit campaign and checkpoint supplement at bc755dd.

A timing pass alone cannot authorize a release. Exit 0 means the measured
gates passed, 1 means hold, and 2 means invalid or incomplete evidence.
"""
import argparse
from collections import Counter, defaultdict
import csv
import json
import re
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from types import SimpleNamespace

from campaign import STEPS, schedule, matches_mode
from diagnostics import commands
from matched import audit, main as recompute
from retention import commands as retention_commands
from stability import STEPS as HORIZONS
from summarize import read, save


SIZES = ("small", "medium", "large")
METRICS = ("overall", "dispatch", "collection")
# Explicitly identify the implementation that actually returned the results.
PROFILES = {
    "automatic": ("Automatic", "Wishbone"),
    "cpu": ("Cpu", "Wishbone"),
    "direct": ("Cpu", "Wishbone"),
    "fixed": ("Cpu", "Wishbone"),
    "gpu": ("Gpu", "Wishbone"),
    "rust": ("Ordered", "Rust"),
    "rust-csr": ("RustCsr", "Rust CSR"),
    "rust-stencil": ("RustStencil", "Rust stencil"),
    "ndarray": ("Ordered", "Ndarray"),
    "faer": ("Faer", "faer"),
    "transpose": ("Transpose", "transpose"),
    "cublas-reuse": ("CuBlasReuse", "cuBLAS"),
    "cublas-pinned": ("CuBlasPinned", "cuBLAS"),
    "cusparse": ("CuSparse", "cuSPARSE"),
    "cusparse-pinned": ("CuSparsePinned", "cuSPARSE"),
}


def require(ok, message):
    if not ok:
        raise ValueError(message)


def records(directory, name):
    with read(directory / (name + ".jsonl.gz")) as f:
        for line in f:
            yield json.loads(line)


def table(path):
    with path.open() as stream:
        return list(csv.DictReader(stream))


def verify_run(run, command, *, fixed=False, cpu_only=False, ram=11 << 30,
               historical=True, package="0.0.1"):
    _, case, size, backend, workers, steps, samples, stats = command
    where = " ".join(command)
    require(run["arguments"] == command and not run.get("error"), where)
    require((run["profile"], run["backend"]) == PROFILES[backend],
            f"wrong implementation {where}")
    control = "fixed" if fixed else backend if backend in ("direct", "fixed") else ""
    require(run["control"] == control and not run["debug_assertions"]
            and run["case"].lower() == case and run["size"].lower() == size
            and run["workers"] == int(workers) and run["steps"] == int(steps)
            and matches_mode(run, stats) and run["shape"]
            and run["dtype"] and run["package"] == package, f"wrong control {where}")
    if control:
        log = run["audit"]
        require(log and log["requests"] and log["kernels"]
                and 1 <= log["workers"] <= int(workers), f"missing plan {where}")
    if cpu_only:
        require(not run["devices"] and backend != "gpu", f"unexpected GPU {where}")
    elif backend in ("automatic", "gpu"):
        devices = run["devices"]
        require(devices and len(devices) == 1 and devices[0]["device"] == 0,
                f"device selection {where}")
        device = devices[0]
        units = 128 if historical else device["physical_units"]
        memory = 8 << 30 if historical else min(8 << 30, device["physical_bytes"])
        require(0 < device["units"] <= units * 7 // 10
                and 0 <= device["peak_bytes"] <= device["capacity_bytes"] <= memory,
                f"device reservation {where}")
    if historical or run["peak_rss_bytes"] is not None:
        require(0 < run["peak_rss_bytes"] <= ram, f"process memory {where}")
    times = [s["recurring_ns"] for s in run["samples"]]
    require(len(times) == int(samples) and all(type(t) is int and t > 0 for t in times)
            and min(times) == run["min_recurring_ns"] and max(times) == run["max_recurring_ns"]
            and median(times) == run["median_recurring_ns"], f"bad sample {where}")
    for s in run["samples"]:
        ops = s["operations"]
        require((ops is None) == (stats in ("disabled", "critical")), f"collection {where}")
        if ops is not None:
            require(ops["calls"] > 0 and 0 <= ops["trials"] <= ops["calls"]
                    and 0 <= ops["overrun_ns"] <= ops["trial_cost_ns"]
                    and 0 <= ops["initial_overrun_ns"] <= ops["initial_trial_cost_ns"],
                    f"trial costs {where}")
            if cpu_only:
                require(ops["gpu"] == 0, f"accelerator work on CPU {where}")
            if control:
                require(ops["gpu"] == ops["trials"] == ops["initial_trials"] == 0,
                        f"fixed plan changed {where}")
    return run


def release_schedule(supplement=False):
    settings = SimpleNamespace(cases=("checkpoint",) if supplement else STEPS,
                               sizes=SIZES, workers=12, samples=11, blocks=4,
                               matched=True, checkpoint_reference=supplement)
    return [[block, cmd] for block, cmd in schedule(settings)]


def verify_campaign(directory, supplement=False):
    expected = release_schedule(supplement)
    with read(directory / "results.manifest.json.gz") as f:
        require(json.load(f) == expected, "manifest differs from the prescribed schedule")
    checks = (directory / "checks.txt").read_text().splitlines()
    require(len(checks) == 173 + int(supplement)
            and ("checked Checkpoint Rust [13]" in checks) == supplement
            and all(s.startswith("checked ") for s in checks),
            "incomplete correctness run")
    automatic = defaultdict(list)
    for (block, cmd), run in zip(expected, records(directory, "results"), strict=True):
        require(block == run["block"], "incorrect block order")
        verify_run(run, cmd)
        if cmd[3] == "automatic":
            automatic[cmd[1], cmd[2]].extend(s["operations"] for s in run["samples"])
    return automatic


def series_costs(directory):
    """Keep the first series and later series visible without filtering the ratios."""
    grouped = defaultdict(list)
    for source, supplement in ((directory, False), (directory / "checkpoint", True)):
        for run in records(source, "results"):
            _, case, size, backend, *_ = run["arguments"]
            if backend != "automatic" or (case == "checkpoint") != supplement:
                continue
            for i, sample in enumerate(run["samples"], start=1):
                grouped[case, size, i].append(sample)
    for (case, size, series), entries in grouped.items():
        require(len(entries) == 4, "missing series in fresh-process blocks")
        yield dict(case=case, size=size, series=series, steps=STEPS[case],
                   setup_us=median(s["setup_ns"] for s in entries) / 1000,
                   first_us=median(s["first_ns"] for s in entries) / 1000,
                   recurring_us=median(s["recurring_ns"] for s in entries) / 1000 / STEPS[case],
                   gpu_calls=median(s["operations"]["gpu"] for s in entries),
                   upload_bytes=median(s["operations"]["upload_bytes"] for s in entries),
                   download_bytes=median(s["operations"]["download_bytes"] for s in entries))


def trial_rows(automatic):
    fields = ("initial_trials", "initial_trial_cost_ns", "initial_overrun_ns",
              "trials", "trial_cost_ns", "overrun_ns")
    for (case, size), ops in automatic.items():
        yield dict(case=case, size=size, samples=len(ops),
                   **{k: sum(o[k] for o in ops) for k in fields},
                   max_trials=max(o["trials"] for o in ops),
                   max_changes=max(o["layout_changes"] for o in ops),
                   max_wait_ns=max(o["memory_wait_ns"] for o in ops))



def verify_sweeps(directory, plans):
    worker_commands = (["--measure", case, "large", "cpu", str(width), str(steps),
                        "11", "summary"]
                       for case, steps in STEPS.items() for width in (1, 6, 12))
    for cmd, run in zip(worker_commands, records(directory, "workers"), strict=True):
        verify_run(run, cmd, fixed=True)
    trace = []
    for cmd, run in zip(commands(), records(directory, "trace"), strict=True):
        verify_run(run, cmd, fixed=True)
        case = cmd[1]
        trace.append(dict(case=case, steps=run["steps"],
                          trace_us=run["median_recurring_ns"] / run["steps"] / 1000,
                          plan_matches=audit(run) == plans[case],
                          audit_workers=run["audit"]["workers"]))
    stability_commands = (["--measure", case, "large", "automatic", "12", str(steps),
                           "11", "summary"] for case in STEPS for steps in HORIZONS)
    memory = defaultdict(list)
    for cmd, run in zip(stability_commands, records(directory, "stability"), strict=True):
        verify_run(run, cmd)
        for s in run["samples"]:
            require(0 <= s["payload_after_drop_bytes"] <= run["wishbone_peak_payload_bytes"]
                    and 0 <= s["payload_live_bytes"] <= run["wishbone_peak_payload_bytes"],
                    "invalid payload accounting")
        memory[cmd[1]].append(run)
    # A new high-water mark can be a one-time workspace. Flag variation
    # after warm-up for review instead of treating it as a leak.
    stability = []
    for case, runs in memory.items():
        retained = [s["payload_after_drop_bytes"] for r in runs for s in r["samples"][1:]]
        stability.append(dict(
            case=case, retained_min_bytes=min(retained), retained_max_bytes=max(retained),
            max_changes=max(s["operations"]["layout_changes"] for r in runs for s in r["samples"]),
            peak_device_bytes=max(r["devices"][0]["peak_bytes"] for r in runs),
            peak_rss_bytes=max(r["peak_rss_bytes"] for r in runs),
            peak_payload_bytes=max(r["wishbone_peak_payload_bytes"] for r in runs)))
    return trace, stability


def verify_retention(directory, memory):
    # A rebound host output stays in the exact-size cache on GPU paths.
    # The longer runs may not raise the previous 512-step high-water mark.
    observed, = [r for r in memory if r["case"] == "batchmvf64"]
    baseline, = [r for r in records(directory, "stability")
                 if r["case"].lower() == "batchmvf64" and r["steps"] == max(HORIZONS)]
    batch, rows, _, columns = baseline["shape"]
    output_bytes = batch * rows * columns * 8
    for cmd, run in zip(retention_commands(), records(directory, "retention"), strict=True):
        verify_run(run, cmd)
        require(run["shape"] == baseline["shape"] and run["dtype"] == baseline["dtype"],
                "retention test changed working set")
        device = cmd[3] != "cpu"
        expected = output_bytes if device else 0
        require(run["wishbone_peak_payload_bytes"] <= baseline["wishbone_peak_payload_bytes"],
                "new host high-water mark")
        if device:
            require(run["devices"][0]["peak_bytes"] <= baseline["devices"][0]["peak_bytes"],
                    "new device high-water mark")
        for sample in run["samples"]:
            require(bool(sample["operations"]["gpu"]) == device
                    and sample["payload_after_drop_bytes"] == expected
                    and sample["operations"]["layout_changes"] == 0,
                    f"unexpected retention on {cmd}")
    return observed["retained_min_bytes"] == 0 and observed["retained_max_bytes"] == output_bytes


def verify_checkpoint(directory):
    rows = table(directory / "checkpoint.csv")
    expected = [(str(n), str(i), mode)
                for n in (13, 8195, 262147) for i in range(12)
                for mode in (("supplied", "shared") if i % 2 == 0 else ("shared", "supplied"))]
    for entry, row in zip(expected, rows, strict=True):
        require((row["n"], row["sample"], row["mode"]) == entry, "checkpoint order")
        require(row["shares_input"] == "true" and
                row["shares_import"] == ("true" if row["mode"] == "shared" else "false"),
                "checkpoint sharing mismatch")
        require(all(int(row[phase + "_ns"]) >= 0 for phase in
                    ("capture", "supply", "verify", "rebuild", "update")),
                "missing checkpoint phase")


def margins(directory, rows):
    """Report the room (or shortfall) in ns per completed step."""
    profiles = {(r["case"], r["size"], r["backend"], r["collection"]): r
                for r in table(directory / "profiles.csv") if r["backend"] in ("direct", "fixed")}
    comparisons = {(r["case"], r["size"]): r for r in table(directory / "comparisons.csv")}
    for r in rows:
        key = (r["case"], r["size"])
        c = comparisons[key]
        direct = float(profiles[*key, "direct", "disabled"]["recurring_us"])
        fixed = float(profiles[*key, "fixed", "disabled"]["recurring_us"])
        summary = float(profiles[*key, "fixed", "summary"]["recurring_us"])
        yield dict(case=key[0], size=key[1], fastest=c["fastest"],
                   overall_ns=1000 * (1.10 * float(c["fastest_us"]) - float(c["automatic_us"])),
                   dispatch_ns=1000 * (1.05 * direct - fixed),
                   collection_ns=1000 * (1.02 * fixed - summary),
                   collection_allowance_ns=20 * fixed, collection_observed_ns=1000 * (summary-fixed),
                   independent=c["direct"] or "unverified")


def campaign_tables(directory, supplement=False):
    automatic = verify_campaign(directory, supplement)
    # Derive the verdict from the raw transcript. Require that published
    # tables reproduce before displaying any acceptance result.
    with TemporaryDirectory() as tmp:
        recompute(directory / "results.jsonl.gz", directory / "results.manifest.json.gz", Path(tmp))
        for name in ("profiles.csv", "comparisons.csv", "matched.csv"):
            require((Path(tmp) / name).read_bytes() == (directory / name).read_bytes(),
                    f"published table differs from recomputation: {name}")
    rows = table(directory / "matched.csv")
    candidate = (directory / "build.txt").read_text().splitlines()[0]
    for row in rows:
        row["candidate"] = candidate
    return rows, list(trial_rows(automatic)), list(margins(directory, rows))


def combine(original, supplement):
    def index(rows):
        return {(r["case"], r["size"]): r for r in rows}
    keys = {(case, size) for case in STEPS for size in SIZES}
    require(len(original) == len(keys) and set(index(original)) == keys,
            "incomplete primary campaign")
    new = index(supplement)
    require(len(supplement) == len(SIZES) and set(new) == {("checkpoint", s) for s in SIZES},
            "incomplete checkpoint qualification")
    return [new.get((r["case"], r["size"]), r) for r in original]


def verify_limits(directory):
    env = (directory / "environment.txt").read_text().splitlines()
    quota, period = map(int, env[0].split())
    require(0 < quota <= 12 * period and 0 < int(env[1]) <= 11 << 30 and int(env[2]) == 0,
            "scope exceeds CPU or memory ceiling")
    build = (directory / "build.txt").read_text().splitlines()
    require(re.fullmatch("[0-9a-f]{40}", build[0]) and
            re.fullmatch("[0-9a-f]{64}  .*compare", build[1]) and
            re.fullmatch("[0-9a-f]{64}  Cargo.lock", build[2]), "missing executable provenance")
    for name in ("sweep-usage.txt", "followup-usage.txt", "final-usage.txt",
                 "retention-usage.txt", "probe-usage.txt"):
        lines = (directory / name).read_text().splitlines()
        counters = dict(line.split() for line in lines[1:])
        require(0 < int(lines[0]) <= 11 << 30 and counters["oom"] == counters["oom_kill"] == "0",
                f"invalid scope usage in {name}")
    supplemental = (directory / "checkpoint" / "build.txt").read_text().splitlines()
    require(build[2:14] == supplemental[2:14], "toolchain or hardware mismatch")


def review(directory, output=None):
    verify_limits(directory)
    verify_checkpoint(directory)
    base = campaign_tables(directory)
    followup = campaign_tables(directory / "checkpoint", True)
    rows, trials, gaps = [combine(a, b) for a, b in zip(base, followup, strict=True)]
    # TRACE and stability used the original instrumented executable.
    plans = {r["case"]: r["plan"] for r in base[0] if r["size"] == "large"}
    trace, memory = verify_sweeps(directory, plans)
    explained = {"batchmvf64"} if verify_retention(directory, memory) else set()
    counts = {k: dict(Counter(r[k + "_status"] for r in rows)) for k in METRICS}
    blockers = {
        "timing": sum(r[k + "_status"] != "passed" for k in METRICS for r in rows),
        "independent_reference_missing": sorted({g["case"] for g in gaps
                                                  if g["independent"] == "unverified"}),
        "observed_layout_changes": sorted({r["case"] for r in trials + memory if r["max_changes"]}),
        "unexplained_retention": [r["case"] for r in memory if r["case"] not in explained
                                  and r["retained_min_bytes"] != r["retained_max_bytes"]],
    }
    hold = any(blockers.values())
    report = dict(candidate=base[0][0]["candidate"],
                  checkpoint_candidate=followup[0][0]["candidate"],
                  cases=len(rows), metrics=counts, blockers=blockers,
                  verified_output_cache=sorted(explained),
                  measured_gates="hold" if hold else "passed")
    if output is not None:
        output.mkdir(exist_ok=True, parents=True)
        for name, data in (("qualification", rows), ("trials", trials), ("trace", trace), ("memory", memory),
                           ("margins", gaps)):
            save(output / (name + ".csv"), data)
        save(output / "series.csv", list(series_costs(directory)))
        (output / "decision.json").write_text(json.dumps(report, indent=2) + "\n")
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    try:
        report = review(args.directory, args.output)
    except (ValueError, KeyError, TypeError, OSError, IndexError, AssertionError) as exc:
        print(f"Invalid evidence: {exc}", file=sys.stderr)
        return 2
    print(json.dumps(report, indent=2))
    return int(report["measured_gates"] == "hold")


if __name__ == "__main__":
    sys.exit(main())
