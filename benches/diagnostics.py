"""Time TRACE separately on the fixed CPU plan, outside release ratios."""
import json
import os
from pathlib import Path
import subprocess
import sys

from campaign import STEPS


def commands():
    for case, steps in STEPS.items():
        yield ["--measure", case, "large", "cpu", "12", str(steps), "11", "trace"]


def main(program, output):
    env = dict(os.environ, WB_CONTROL="fixed")
    with output.open("x") as raw:
        for cmd in commands():
            proc = subprocess.run([program, *cmd], env=env, check=True, text=True,
                                  stdout=subprocess.PIPE, timeout=600)
            run = json.loads(proc.stdout)
            if run["collection"] != "TRACE" or run["control"] != "fixed" or not run["audit"]:
                raise ValueError(cmd)
            run["arguments"] = cmd
            print(json.dumps(run, separators=(",", ":")), file=raw, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
