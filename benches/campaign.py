"""Run each checked workload in a fresh process and keep complete samples.

Build the CUDA compare benchmark first. Invoke this script with the path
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

# Use the same step count across all profiles within a case.
STEPS = dict(dense=53, strided=53, sparse=101, particles=101, field=401,
             graph=501, contract=151, checkpoint=31,
             map=401, stencil=401, convolution=401, sum=101,
             densef32=53, batchf64=53, batchmvf64=101, family=53, add=101,
             dot=101, norm=101, complexf64=53, transpose=101)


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
    if case in ("field", "stencil", "convolution", "map") and workers > 1:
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


def schedule(args):
    for block in range(args.blocks):
        for size in args.sizes:
            for case in args.cases:
                entries = list(profiles(case, args.workers))
                if case == "checkpoint" and args.checkpoint_reference:
                    entries.append(("rust", 1, "disabled"))
                if args.matched:
                    entries = [(("fixed" if b == "cpu" and w == args.workers else b),w,c)
                               for b,w,c in entries]
                    entries.append(("direct",args.workers,"disabled"))
                if block % 2:
                    entries.reverse()
                for backend, count, stats in entries:
                    yield block, ["--measure", case, size, backend, str(count),
                                  str(STEPS[case]), str(args.samples), stats]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", required=True, type=int)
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
    failures = 0
    with args.output.open("x") as out:
        for block, cmd in manifest:
            _, case, size, backend, count, steps, _, stats = cmd
            start = time.monotonic_ns()
            try:
                env = os.environ.copy()
                env.pop("WB_CONTROL", None)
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
                        or data["collection"].lower() != stats
                        or data["steps"] != int(steps) or len(times) != args.samples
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
        raise SystemExit(f"{failures} configurations failed, see {args.output}")


if __name__ == "__main__":
    main()
