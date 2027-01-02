"""Check Wishbone and sample all workload families within five minutes of wall time."""
import argparse
import os
import signal
from statistics import median
import subprocess
import sys
import time

import benchmark
import campaign
import catalog
from procedure import GIB, ROOT, Procedure, common, digest, limits, main, stamp, write_json
from verify import check_sources, suite_counts

BUDGET = 300


def schedule(workers):
    """One pair per workload. Alternate which member goes first across workloads."""
    entries = []
    for index, case in enumerate(campaign.STEPS):
        threads = workers if case in campaign.FIELD else 1
        pair = [("automatic", workers, "critical"), ("rust", threads, "disabled")]
        if index % 2:
            pair.reverse()
        for backend, count, mode in pair:
            entries.append([0, ["--measure", case, "large", backend, str(count), "11", "3", mode]])
    return entries


def timings(rows):
    pairs = {}
    for row in rows:
        _, case, size, backend, workers, steps, _, _ = row["arguments"]
        item = pairs.setdefault(case, dict(case=case, size=size, steps=int(steps)))
        item[backend + "_workers"] = int(workers)
        for field in ("setup", "first", "recurring"):
            value = median(s[field + "_ns"] for s in row["samples"])
            if field == "recurring":
                value /= int(steps)
            item[backend + "_" + field + "_us"] = value / 1000
    for item in pairs.values():
        item["automatic_over_rust"] = item["automatic_recurring_us"] / item["rust_recurring_us"]
    return list(pairs.values())


def measure(proc, workers, cuda):
    from report import checked, physics_results

    coverage = catalog.run(proc, timed=True, hardware=cuda)
    benchmark.physics(proc)
    physics = physics_results(proc.out / "physics.csv")
    manifest = schedule(workers)
    write_json(proc.out / "results.manifest.json", manifest)
    proc.info["comparison_environment"] = dict(WISHBONE_MEASURE="1", WISHBONE_MEMORY_AUDIT="1")
    os.environ.update(proc.info["comparison_environment"])
    binary = proc.driver()
    raw = proc.out / "results.jsonl"
    campaign.run(binary, raw, manifest)
    if digest(binary) != proc.info["executable_sha256"]:
        raise ValueError("comparison executable changed during the run")
    benchmark.compress(raw)
    settings = dict(cpu_only=not cuda, paired_logging=True)
    rows = timings(checked(proc.out, "results", manifest, settings, proc.info))
    catalog.save_csv(proc.out.parent / "timings.csv", rows)
    return dict(catalog=coverage, physics=physics, comparison_checks=proc.info["checks"],
                workloads=rows)


def run(args, resources):
    if not args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    proc = Procedure(args, "fast", resources)
    check_sources(proc)
    tests = ["cargo", "test", *proc.flags, "-p", "wishbone", "-p", "wishbone-physics",
             "--features", "wishbone/realtime", *proc.features, "--lib", "--tests", "--",
             "--test-threads=1"]
    host = proc.run("host.log", tests, {"CUDA_VISIBLE_DEVICES": ""})
    suites = dict(host=suite_counts(host.read_text()))
    if args.cuda:
        hardware = proc.run("hardware.log", [*tests, "--ignored"])
        suites["hardware"] = suite_counts(hardware.read_text())
        if suites["hardware"]["passed"] != suites["host"]["ignored"]:
            raise ValueError("device test count differs from the hidden-device run")
    print(suites, flush=True)
    summary = measure(proc, args.workers, args.cuda)
    proc.finish()
    write_json(proc.out.parent / "summary.json", dict(
        profile="fast", release_eligible=False, revision=proc.info["revision"],
        changes=proc.info["changes"], cuda=args.cuda, workers=args.workers, suites=suites, **summary))


def stop_tree(child):
    if os.name == "posix":
        try:
            os.killpg(child.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass
    else:
        subprocess.run(["taskkill", "/PID", str(child.pid), "/T", "/F"], check=False)
    child.wait()


def supervise(command, out, start, budget):
    """Keep the watchdog outside the group containing Cargo, rustc and test processes."""
    status = dict(profile="fast", release_eligible=False, budget_seconds=budget, state="running")
    path = out / "status.json"
    write_json(path, status)
    code = 1
    try:
        child = subprocess.Popen(command, start_new_session=True)
        try:
            code = child.wait(timeout=max(0, budget - (time.monotonic() - start)))
        except subprocess.TimeoutExpired:
            stop_tree(child)
            code = 124
        except BaseException:
            stop_tree(child)
            raise
        if time.monotonic() - start >= budget:
            code = 124
        return code
    finally:
        state = {0: "passed", 124: "incomplete"}.get(code, "failed")
        elapsed = time.monotonic() - start
        write_json(path, dict(status, state=state, elapsed_seconds=elapsed, exit_code=code))
        print(f"Fast development run {state} in {elapsed:.1f}s. See {out}", flush=True)


def fast():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--_worker", action="store_true", help=argparse.SUPPRESS)
    args = parser.parse_args()
    start = time.monotonic()
    resources = limits(args)
    if args.workers < 2:
        parser.error("the worker tests require at least two admitted CPUs")
    if args.cuda and (args.workers < 4 or (resources["ram_bytes"] or 0) <= 8 * GIB):
        parser.error("device tests need at least four CPUs and more than 8 GiB of job RAM")
    if args._worker:
        run(args, resources)
        return
    out = (args.output or ROOT / "target" / "fast" / stamp()).resolve()
    out.mkdir(parents=True, exist_ok=False)
    command = [sys.executable, __file__, "--_worker", "--external-limits",
               "--workers", str(args.workers), "--output", str(out / "run")]
    if args.cuda:
        command.append("--cuda")
    if args.offline:
        command.append("--offline")
    # A scheduler can terminate the supervisor before its own deadline.
    # Unwind through the same cleanup as a keyboard interrupt.
    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(128 + signum))
    raise SystemExit(supervise(command, out, start, BUDGET))


if __name__ == "__main__":
    main(fast)
