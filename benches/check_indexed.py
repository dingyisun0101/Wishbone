"""Check the complete indexed benchmark schedule, replay digests and sample counts."""
import argparse
import csv
import re
from collections import defaultdict
from pathlib import Path
from statistics import median


LAWS = ("normal", "unit", "integer", "bernoulli")
MODES = ("1", "12", "gpu", "automatic")


def require(condition, description):
    if not condition:
        raise ValueError(description)


def read(path):
    with path.open(encoding="utf-8", newline="") as stream:
        return list(csv.DictReader(stream))


def sampling(directory):
    rows = read(directory / "samples.csv")
    events = iter((directory / "placement.txt").read_text().splitlines())
    require(len(rows) == 8 * 49, "incomplete sampling run")
    hashes = defaultdict(set)
    maximum = 0.0
    for block, mode in enumerate((*MODES, *reversed(MODES))):
        device = mode in ("gpu", "automatic")
        if device:
            desc = next(events, "")
            units = [int(x) for x in re.findall(r"units: (\d+)", desc)]
            require(len(units) == 2 and 0 < units[1] * 10 <= units[0] * 7,
                    "GPU unit limit")
            cap = re.search(r"capacity: (\d+)", desc)
            require(cap and 0 < int(cap[1]) <= 8 << 30, "device budget")
        offset = block * 49
        setup = rows[offset]
        require((setup["mode"], setup["law"], setup["draw"]) == (mode, "setup", "0")
                and int(setup["ns"]) > 0, "runtime setup")
        for i, law in enumerate(LAWS):
            calls = 23 if device else 0
            require(next(events, "") == f"{mode} {law} GPU calls including replay {calls}",
                    f"unexpected placement for {mode} {law}")
            for draw in range(12):
                row = rows[offset + 1 + i * 12 + draw]
                require((row["mode"], row["law"], int(row["draw"])) == (mode, law, draw),
                        f"incorrect sample order in block {block}")
                require(int(row["ns"]) > 0 and re.fullmatch("[0-9a-f]{64}", row["sha256"]),
                        "duration or digest")
                error = float(row["max_abs_error"])
                approximate = device and law == "normal"
                require(0 <= error <= (1e-13 if approximate else 0), "sample disagreement")
                maximum = max(maximum, error)
                hashes[law, draw, approximate].add(row["sha256"])
    require(next(events, None) is None, "unexpected extra placement record")
    require(all(len(h) == 1 for h in hashes.values()), "inconsistent replay digest")
    print(f"maximum absolute difference {maximum:.4g}")
    return rows


def pairs(directory):
    rows = read(directory / "pairs.csv")
    expected = []
    methods = ["wishbone", "direct", "sorted"]
    for reverse in (False, True):
        for n, count in ((256, 2011), (4096, 28707)):
            for method in methods[::-1] if reverse else methods:
                expected.extend((str(reverse).lower(), n, method, i, count) for i in range(12))
    observed = [(r["reverse"], int(r["n"]), r["method"], int(r["draw"]), int(r["count"]))
                for r in rows if int(r["ns"]) > 0]
    require(len(rows) == len(expected) and observed == expected, "pair schedule or count")
    return rows


def report(rows, keys):
    grouped = defaultdict(list)
    for row in rows:
        if int(row["draw"]):
            grouped[tuple(row[k] for k in keys)].append(int(row["ns"]))
    for key, times in grouped.items():
        require(len(times) == 22, "expected two blocks of 11 draws")
        print(*key, *(f"{median(t)/1000:.2f}" for t in (times, times[:11], times[11:])))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    print("recurring microseconds, pooled and each block")
    report(sampling(root), ("law", "mode"))
    report(pairs(root), ("n", "method"))
