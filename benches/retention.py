"""Check the batch matrix-vector workspace on either side of GPU admission."""
import json
import os
from pathlib import Path
import subprocess
import sys


def commands(width=12):
    for mode, workers, steps in [
        ("cpu", width, 512), ("gpu", 1, 512),
        ("automatic", width, 1024), ("automatic", width, 2048),
    ]:
        yield ["--measure", "batchmvf64", "large", mode, str(workers), str(steps), "11", "summary"]


def main(program, output):
    env = dict(os.environ, WISHBONE_MEMORY_AUDIT="1")
    env.pop("WB_CONTROL", None)
    with output.open("x") as raw:
        for cmd in commands():
            proc = subprocess.run([program, *cmd], env=env, check=True, text=True,
                                  stdout=subprocess.PIPE, timeout=600)
            run = json.loads(proc.stdout)
            run["arguments"] = cmd
            print(json.dumps(run, separators=(",", ":")), file=raw, flush=True)


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
