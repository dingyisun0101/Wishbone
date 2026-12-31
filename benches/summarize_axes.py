"""Compare the two CUDA schedules on matched resident input for each axis shape."""
import argparse
import csv
import gzip
from collections import defaultdict
from pathlib import Path
from statistics import median


def summarize(path):
    timings = defaultdict(dict)
    opener = gzip.open if path.suffix == ".gz" else open
    with opener(path, "rt", encoding="utf-8") as source:
        for line in source:
            if line.startswith("test context"):
                line = line.partition(" ... ")[2]
            if not line.startswith("axes,"):
                continue
            (_, units, dtype, op, groups, terms, width, trial, steps,
             serial, tree, subset, decision) = line.strip().split(",")
            key = (int(units), subset, dtype, op, int(groups), int(terms), int(width))
            if (steps != "7" or decision not in ("true", "false")
                    or int(trial) in timings[key] or min(int(serial), int(tree)) <= 0):
                raise ValueError(f"invalid or repeated timing {key}")
            timings[key][int(trial)] = (int(serial), int(tree), decision == "true")
    if not timings:
        raise ValueError("no axis timings")
    ratios = defaultdict(list)
    for key, rounds in timings.items():
        if set(rounds) != set(range(1, 7)):
            raise ValueError(f"incomplete comparison {key}")
        serial, tree, chosen = zip(*rounds.values())
        if len(set(chosen)) != 1:
            raise ValueError(f"unstable selection {key}")
        times = median(serial), median(tree)
        ratio = times[chosen[0]] / min(times)
        units, sample = key[:2]
        for subset in (sample, "all"):
            ratios[units, subset].append((ratio, key[2:], *times, chosen[0]))
    for (units, subset), values in sorted(ratios.items(), reverse=True):
        worst, shape, serial, tree, choice = max(values)
        yield dict(units=units, subset=subset, configurations=len(values),
                   faster_or_tied=sum(v[0] == 1 for v in values),
                   within_10_percent=sum(v[0] <= 1.1 for v in values),
                   worst_ratio=worst, worst_shape=" ".join(map(str, shape)),
                   serial_ns=serial, tree_ns=tree, selected="tree" if choice else "serial")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("transcript", type=Path)
    parser.add_argument("output", type=Path)
    opts = parser.parse_args()
    rows = list(summarize(opts.transcript))
    with opts.output.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
