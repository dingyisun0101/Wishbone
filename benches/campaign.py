"""Run each checked workload in a fresh process and keep complete samples.

Build the compare benchmark first. Invoke this script with the path
printed by Cargo, a new output file and an explicit CPU worker budget.
Enforce process memory and CPU ceilings externally for the full group.
"""
import argparse
import os
import json
import statistics
import subprocess
import time
from pathlib import Path
from types import SimpleNamespace

# Use the same step count across all profiles within a case.
STEPS = dict(dense=53, strided=53, sparse=101, particles=101, field=401,
             graph=501, contract=151, checkpoint=31,
             map=401, stencil=401, convolution=401, sum=101,
             densef32=53, batchf64=53, batchmvf64=101, family=53, add=101,
             dot=101, norm=101, complexf64=53, transpose=101)


FIELD = ("field", "stencil", "convolution", "map")
SIZES = ("small", "medium", "large")


# Pin the comparison before collecting any samples. Frozen earlier plans
# omit it and can be replayed unchanged.
SUSTAINED = dict(size="large", mode="critical", reference="independent", limit=1.10)


def plan(cases, sizes, workers, cpu_only, diagnostics, *, paired_logging=True, sustained=True):
    settings = dict(cases=list(cases), sizes=list(sizes), workers=workers, cpu_only=cpu_only,
                diagnostics=diagnostics, matched=True, samples=11, blocks=4,
                checkpoint_reference=True)
    if paired_logging:
        settings["paired_logging"] = True
        if sustained:
            settings["sustained"] = SUSTAINED.copy()
    return settings


def matches_mode(row, mode):
    """The critical control uses SUMMARY with the shipping threshold."""
    actual = row["collection"].lower()
    if mode == "critical":
        return actual == "summary" and row.get("minimum_severity") == "Critical"
    return actual == mode and row.get("minimum_severity", "Normal") == "Normal"


def matched_schedule(settings):
    return [[block, cmd] for block, cmd in schedule(SimpleNamespace(**settings))]


def diagnostics(settings):
    """Large diagnostic runs never contribute to matched ratios."""
    if not settings["diagnostics"]:
        return
    from retention import commands as retention_commands
    from stability import STEPS as HORIZONS
    width = settings["workers"]
    for case in settings["cases"]:
        steps = str(STEPS[case])
        for threads in sorted({1, max(1, width // 2), width}):
            yield "workers", ["--measure", case, "large", "fixed", str(threads),
                              steps, "11", "summary"]
        yield "trace", ["--measure", case, "large", "fixed", str(width), steps, "11", "trace"]
        for n in HORIZONS:
            yield "stability", ["--measure", case, "large", "automatic", str(width),
                                str(n), "11", "summary"]
    if "batchmvf64" in settings["cases"]:
        for cmd in retention_commands(width):
            if not settings["cpu_only"] or cmd[3] != "gpu":
                yield "retention", cmd


def valid_sizes(cases, sizes):
    custom = set(cases) <= {*FIELD, "sparse"}
    return all(size in SIZES or (custom and size.startswith("rows=")
               and size[5:].isascii() and size[5:].isdecimal()
               and 3 <= int(size[5:]) <= 2_097_152 and str(int(size[5:])) == size[5:])
               for size in sizes)


def profiles(case, workers):
    yield "automatic", workers, "summary"
    for mode in ("disabled", "summary"):
        yield "cpu", workers, mode
        if case not in ("graph", "checkpoint"):
            yield "gpu", 1, mode
    if case != "checkpoint":
        yield "rust", 1, "disabled"
    if case not in ("graph", "sparse", "checkpoint"):
        yield "ndarray", 1, "disabled"
    if case in FIELD and workers > 1:
        yield "cpu", 1, "summary"
        yield "rust", workers, "disabled"
    if case == "sparse":
        yield "rust-csr", workers, "disabled"
        yield "rust-stencil", workers, "disabled"
        yield "faer", workers, "disabled"
        yield "cusparse", 1, "disabled"
        yield "cusparse-pinned", 1, "disabled"
    if case in ("dense", "densef32", "batchf64", "strided", "contract",
                "family", "complexf64", "norm"):
        yield "faer", workers, "disabled"
    if case in ("dense", "densef32", "batchf64", "batchmvf64", "strided",
                "contract", "family", "complexf64", "norm", "dot"):
        yield "cublas-reuse", 1, "disabled"
        yield "cublas-pinned", 1, "disabled"

    if case == "transpose":
        yield "transpose", 1, "disabled"


def accelerator_profile(backend):
    return backend == "gpu" or backend.startswith(("cublas", "cusparse"))


def schedule(args):
    for block in range(args.blocks):
        for size in args.sizes:
            for case in args.cases:
                entries = list(profiles(case, args.workers))
                if getattr(args, "cpu_only", False):
                    entries = [e for e in entries if not accelerator_profile(e[0])]
                if case == "checkpoint" and args.checkpoint_reference:
                    entries.append(("rust", 1, "disabled"))
                if args.matched:
                    entries = [(("fixed" if b == "cpu" and w == args.workers else b),w,c)
                               for b,w,c in entries]
                    entries.append(("direct",args.workers,"disabled"))
                steps = STEPS[case]
                if getattr(args, "paired_logging", False):
                    # Keep overhead controls adjacent and reverse the whole
                    # sequence on odd blocks to balance order effects.
                    controls = [("direct", args.workers, "disabled"),
                                ("fixed", args.workers, "disabled"),
                                ("fixed", args.workers, "critical"),
                                ("fixed", args.workers, "summary"),
                                ("automatic", args.workers, "critical"),
                                ("automatic", args.workers, "summary")]
                    entries = controls + [e for e in entries if e not in controls]
                    if size == "small":
                        steps = max(steps, 1001)
                if block % 2:
                    entries.reverse()
                for backend, count, stats in entries:
                    yield block, ["--measure", case, size, backend, str(count),
                                  str(steps), str(args.samples), stats]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--cpu-only", action="store_true",
                        help="omit accelerator profiles and use a CPU-only compare build")
    parser.add_argument("--matched", action="store_true", help="include internal fixed CPU controls")
    parser.add_argument("--checkpoint-reference", action="store_true",
                        help="include the independent little-endian dense F64 checkpoint")
    parser.add_argument("--cases", choices=STEPS, nargs="+", default=list(STEPS))
    parser.add_argument("--samples", type=int, default=11)
    parser.add_argument("--sizes", choices=("small", "medium", "large"),
                        nargs="+", default=["large"])
    parser.add_argument("--blocks", type=int, default=1)
    args = parser.parse_args()
    if args.blocks < 1:
        parser.error("use at least one block")
    if args.workers < 1 or not 3 <= args.samples <= 101:
        parser.error("use at least one worker and 3 to 101 samples")
    program = args.program.resolve(strict=True)
    manifest = list(schedule(args))
    with args.output.with_suffix(".manifest.json").open("x") as f:
        json.dump(manifest, f, indent=1)
    subprocess.run([program, "--check"], check=True, timeout=180, stdout=subprocess.DEVNULL)
    run(program, args.output, manifest)


def run(program, output, manifest):
    """One process per entry. Keep a failed row so replay cannot overlook it."""
    failures = 0
    with output.open("x") as out:
        for block, cmd in manifest:
            _, case, size, backend, count, steps, samples_arg, stats = cmd
            start = time.monotonic_ns()
            try:
                env = os.environ.copy()
                env.pop("WB_CONTROL", None)
                env["RAYON_NUM_THREADS"] = count
                invocation = list(cmd)
                if backend in ("direct", "fixed"):
                    env["WB_CONTROL"] = backend
                    invocation[3] = "cpu"
                result = subprocess.run([program, *invocation], env=env, check=True, timeout=600,
                                        capture_output=True, text=True)
                elapsed = time.monotonic_ns() - start
                data = json.loads(result.stdout)
                if backend in ("direct","fixed") and (data.get("control")!=backend or not data.get("audit")):
                    raise ValueError("missing fixed plan audit")
                samples = data["samples"]
                times = [s["recurring_ns"] for s in samples]
                if (data["case"].lower() != case or data["workers"] != int(count)
                        or not matches_mode(data, stats)
                        or data["steps"] != int(steps) or len(times) != int(samples_arg)
                        or statistics.median(times) != data["median_recurring_ns"]
                        or data["debug_assertions"]):
                    raise ValueError("Inconsistent sample")
                data["process_ns"] = elapsed
                status = f"{statistics.median(times)/int(steps)/1000:.2f} µs"
            except (subprocess.SubprocessError, ValueError, KeyError) as exc:
                failures += 1
                data = {"error": str(exc), "detail": str(getattr(exc, "stderr", ""))[-1000:]}
                status = "FAILED"
            data.update(arguments=cmd, block=block)
            print(json.dumps(data, separators=(",", ":")), file=out, flush=True)
            print(block, case, size, backend, count, stats, status, flush=True)
    if failures:
        raise SystemExit(f"{failures} configurations failed, see {output}")


if __name__ == "__main__":
    main()
