"""Run each checked workload in a fresh process and keep complete samples.

Build the CUDA compare benchmark first. Invoke this script with the path
printed by Cargo, a new output file and an explicit CPU worker budget.
Enforce process memory and CPU ceilings externally for the full group.
"""
import argparse
import json
import statistics
import subprocess
import sys
from pathlib import Path

# Use the same step count across all profiles within a case.
STEPS = dict(dense=53, strided=53, sparse=101, particles=101, field=401,
             graph=501, contract=151, checkpoint=31,
             map=401, stencil=401, convolution=401, sum=101)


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
    if case in ("dense", "strided", "contract"):
        yield "faer", workers, "disabled"
        yield "cublas-reuse", 1, "disabled"
        yield "cublas-pinned", 1, "disabled"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--workers", required=True, type=int)
    parser.add_argument("--cases", choices=STEPS, nargs="+", default=list(STEPS))
    parser.add_argument("--samples", type=int, default=11)
    args = parser.parse_args()
    if args.workers < 1 or not 3 <= args.samples <= 101:
        parser.error("use at least one worker and 3 to 101 samples")
    program = args.program.resolve(strict=True)
    subprocess.run([program, "--check"], check=True, timeout=180, stdout=subprocess.DEVNULL)
    with args.output.open("x") as out:
        for case in args.cases:
            for backend, count, stats in profiles(case, args.workers):
                cmd = ["--measure", case, "large", backend, str(count),
                       str(STEPS[case]), str(args.samples), stats]
                result = subprocess.run([program, *cmd], check=True, timeout=600,
                                        stdout=subprocess.PIPE, text=True)
                data = json.loads(result.stdout)
                samples = data["samples"]
                times = [s["recurring_ns"] for s in samples]
                if (data["case"].lower() != case or data["workers"] != count
                        or data["collection"].lower() != stats
                        or data["steps"] != STEPS[case] or len(times) != args.samples
                        or statistics.median(times) != data["median_recurring_ns"]
                        or data["debug_assertions"]):
                    sys.exit(f"Inconsistent sample for {cmd}")
                data["arguments"] = cmd
                print(json.dumps(data, separators=(",", ":")), file=out, flush=True)
                print(case, backend, count, stats, f"{statistics.median(times)/STEPS[case]/1000:.2f} µs",
                      flush=True)


if __name__ == "__main__":
    main()
