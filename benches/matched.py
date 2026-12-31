"""Resample complete four-block campaigns. Never resample individual timings."""
from collections import defaultdict
from hashlib import sha256
from itertools import product
import json
from pathlib import Path
import sys

import numpy as np
from summarize import read, save, summarize


def audit(run):
    if not run.get("audit"):
        raise ValueError("missing plan audit")
    plan = dict(run["audit"])
    plan.pop("workers")
    plan.update(shape=run["shape"], dtype=run["dtype"], workers=run["workers"])
    return sha256(json.dumps(plan, sort_keys=True).encode()).hexdigest()


def assess(group, independent=False):
    control = {}
    for label in ("direct", "fixed", "summary", "automatic"):
        def select(key):
            name, _, collection = key
            if label == "summary":
                return name == "fixed" and collection == "summary"
            return name == label and (label == "automatic" or collection == "disabled")
        control[label], = [key for key in group if select(key)]
    sign = {audit(run) for label, key in control.items() if label != "automatic"
            for run in group[key]}
    if not all(len(runs) == 4 and {r["block"] for r in runs} == set(range(4))
               for runs in group.values()):
        raise ValueError("incomplete blocks")
    ids = np.array(list(product(range(4), repeat=4)))
    def estimates(runs):
        data = np.array([[s["recurring_ns"] for s in r["samples"]] for r in runs])
        if data.shape != (4, 11):
            raise ValueError("expected four blocks of eleven samples")
        return np.r_[np.median(data), np.median(data[ids],axis=(1,2))]
    values = {key:estimates(runs) for key,runs in group.items()}
    best = np.minimum.reduce([v for k,v in values.items() if k[0] != "direct" and k[2]=="disabled"])
    direct, fixed, summary, automatic = [values[k] for k in control.values()]
    columns = dict(fingerprints=len(sign), plan=" ".join(sorted(sign)))
    for name, ratio, limit in [("overall",automatic/best,1.10),
                               ("dispatch",fixed/direct,1.05),
                               ("collection",summary/fixed,1.02)]:
        low, high = np.quantile(ratio[1:], [.025,.975])
        status = "failed" if low>limit else "passed" if high<=limit else "unverified"
        if len(sign)!=1 and name!="overall":
            status = "unverified"
        columns.update({name:ratio[0], name+"_low":low, name+"_high":high, name+"_status":status})
    if independent:
        references = [v for k, v in values.items()
                      if k[2] == "disabled" and k[0] not in ("direct", "fixed", "cpu", "gpu")]
        if not references:
            raise ValueError("missing independent reference")
        ratio = automatic / np.minimum.reduce(references)
        low, high = np.quantile(ratio[1:], [.025, .975])
        columns.update(independent=ratio[0], independent_low=low, independent_high=high)
    return columns


def main(raw, manifest, out, *, independent=False):
    summarize(raw,manifest,out)
    groups = defaultdict(lambda:defaultdict(list))
    with read(raw) as f:
        for line in f:
            run = json.loads(line)
            _,case,size,backend,workers,_,_,stats = run["arguments"]
            groups[case,size][backend,workers,stats].append(run)
    rows = [dict(case=case, size=size, **assess(group, independent))
            for (case,size),group in groups.items()]
    save(out/"matched.csv", rows)
    for name in ("overall","dispatch","collection"):
        print(name, {status:sum(r[name+"_status"]==status for r in rows)
                     for status in ("passed","failed","unverified")})


if __name__ == "__main__":
    main(*map(Path, sys.argv[1:]))
