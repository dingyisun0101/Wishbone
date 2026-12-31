"""Large CPU workloads at three admitted widths, with the same validation as release runs."""
import json
import os
from pathlib import Path
from statistics import median
import subprocess
import sys

from campaign import STEPS
from summarize import save


def main(program, out):
    rows = []
    with (out / "workers.jsonl").open("x") as raw:
        for case, steps in STEPS.items():
            for workers in (1, 6, 12):
                command = ["--measure", case, "large", "cpu", str(workers), str(steps),
                           "11", "summary"]
                env = dict(os.environ, RAYON_NUM_THREADS=str(workers), WB_CONTROL="fixed")
                result = subprocess.run([program, *command], env=env, check=True, text=True,
                                        stdout=subprocess.PIPE, timeout=300)
                r = json.loads(result.stdout)
                s = r["samples"]
                if (r["debug_assertions"] or r["case"].lower() != case
                        or r["workers"] != workers or r["control"] != "fixed"
                        or r["steps"] != steps or len(s) != 11 or not r["audit"]
                        or any(x["operations"]["gpu"] for x in s)):
                    raise ValueError(command)
                r["arguments"] = command
                print(json.dumps(r, separators=(",", ":")), file=raw, flush=True)
                rows.append(dict(case=case, admitted=workers, audit_workers=r["audit"]["workers"],
                                 recurring_us=median(x["recurring_ns"] for x in s)/steps/1000,
                                 first_us=s[0]["first_ns"]/1000,
                                 payload_peak=r["wishbone_peak_payload_bytes"],
                                 peak_rss=r["peak_rss_bytes"]))
                print(case, workers, round(rows[-1]["recurring_us"], 2), flush=True)
    save(out / "workers.csv", rows)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
