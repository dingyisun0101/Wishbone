"""Probe repeated automatic workloads at four horizons in fresh processes."""
import argparse
import json
import statistics
import subprocess
from pathlib import Path

CASES = ("dense", "strided", "sparse", "particles", "field", "stencil",
         "graph", "contract", "checkpoint")
STEPS = (1, 8, 64, 512)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("program",type=Path)
    parser.add_argument("output",type=Path)
    parser.add_argument("--workers", required=True, type=int)
    args = parser.parse_args()
    program = args.program.resolve(strict=True)
    with args.output.open("x") as out:
        for case in CASES:
            for steps in STEPS:
                command = ["--measure", case, "large", "automatic",
                           str(args.workers), str(steps), "11", "summary"]
                result = subprocess.run([program,*command], text=True, check=True,
                                        stdout=subprocess.PIPE, timeout=300)
                data = json.loads(result.stdout)
                samples = data["samples"]
                if (data["profile"] != "Automatic" or data["debug_assertions"]
                        or data["case"].lower() != case or data["steps"] != steps
                        or data["workers"] != args.workers or len(samples) != 11
                        or any(s["operations"] is None for s in samples)):
                    raise ValueError(f"invalid sample for {command}")
                data["arguments"] = command
                print(json.dumps(data,separators=(",",":")), file=out,flush=True)
                times = [s["recurring_ns"]/steps/1000 for s in samples]
                changes = [s["operations"]["layout_changes"] for s in samples]
                print(case, steps, f"{statistics.median(times):.2f} µs",
                      max(changes), "maximum changes", flush=True)


if __name__=="__main__":
    main()
