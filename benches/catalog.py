"""Run the public catalog as checked fixtures and join results to exact Rust declarations."""
import argparse
from collections import Counter
import csv
import gzip
import hashlib
import json
import os
from pathlib import Path
import re
from statistics import median
import sys

from procedure import Procedure, common, limits, main, write_json

ARTIFACT = "catalog.json.gz"
BASE_DEVICE = {"Device.ordinal", "Device.memory", "Device.units", "Execution.device", "Execution.Device"}
DEVICE = BASE_DEVICE | {
    "Prepared.submit", "Prepared.try_complete", "Prepared.observe_components", "StepError.Unobserved",
    "Observed.execute", "Observed.finish", "Observed.read_component", "Observed.statistics",
    "Observed.submit", "Observed.try_complete", "Observed.write_component",
}
STARTUP = {"RuntimeConfig.start_managed", "RuntimeConfig.start"}
REPEATS = 11


def key(entry):
    """A new impl with the same short name must never inherit an existing check."""
    kind, header = entry["kind"], entry["impl"]
    path = entry["path"].split("::")
    name = path[-1]
    if kind in {"fn", "constant"}:
        return name
    if kind == "macro":
        return ".".join(path[1:])
    if kind == "struct" and (re.search(r"\(\s*pub ", entry["declaration"])
                             or re.fullmatch(r"pub struct \w+;", entry["declaration"])):
        return "ctor." + name
    if kind == "variant" and "(" in entry["declaration"]:
        return ".".join(path[1:] if path[-2] == "EdgeIds" else path[-2:])
    if kind not in {"method", "associatedconstant"}:
        return None
    owner = path[-2]
    part = []
    if owner == "Calculation":
        receiver = re.search(r"\bCalculation<(\w+)", header)[1]
        if receiver == "T":
            if name == "finish":
                part = ["transfer" if "Transfer<" in header else
                        "owned" if "Owned<" in header else "mut"]
        else:
            owner = receiver
            if "Transfer<" in header:
                part = ["transfer"]
            elif "Owned<" in header:
                part = ["owned"]
            elif "S: Slot<" in header:
                part = ["slot"]
            elif "Family<Index," in header:
                part = ["index"]
            elif "Scalar<Complex," in header:
                part = ["complex"]
            elif receiver in {"Family", "Vector", "Matrix"} and "ViewMut<" in header:
                part = ["write" if "&mut " in header else "writable"]
            elif receiver in {"Family", "Vector", "Matrix"} and "View<" in header:
                part = ["read"]
            else:
                part = ["mutate" if "&mut " in header else "new"]
    elif owner == "Expression" and "Expression<Complex," in header:
        part = ["complex"]
    elif owner in {"Vector", "Family", "Matrix"} and "ViewMut<" in header:
        part = ["view"]
    return ".".join([owner, *part, name])


def index(entries):
    codes = [k for row in entries if (k := key(row))]
    repeated = [k for k, n in Counter(codes).items() if n != 1]
    if repeated or not codes:
        raise ValueError(f"empty or ambiguous catalog key mapping {repeated}")
    return set(codes)


def parse(output):
    for line in output.splitlines():
        if line.startswith("CATALOG\t"):
            _, labels, ns = line.split("\t")
            yield dict(labels=labels.split(), ns=json.loads(ns))


def contract(entries):
    """Pin the declarations, including fields, impl headers and overload bounds."""
    encoded = sorted(json.dumps(e, sort_keys=True, separators=(",", ":")) for e in entries)
    return hashlib.sha256("\n".join(encoded).encode()).hexdigest()


# Review changed signatures and fixture coverage before updating this digest.
REVIEWED = "bfc0aa29fc0387927400c042b8ead17c88ed59e2c4b08f619cb4c6ea9b044fff"
BEFORE_SCHEDULING = "a47d49714aa95fd7dbd728f9e9e3275cccda7158c5428eb294dcfda6cf2a52ec"
BEFORE_INDEXED_WORDS = "f972c766a8083539ecfc54b23fd94e545a01ddeed8e2936760f5c1ddb1e35171"
CUDA_REALTIME = "f66f1ea1a296efa6dba18f982adbf73ed1f834b99961cf4fb67410da438da92d"
CPU_REALTIME = "a283d19cb1976faab9e5bb1ca166655fae74ff81577b38c6b85b905bbaf9a848"
BEFORE_REALTIME = "1e587c85bf2ba561d95be881a13a18931a1dea0f31f83eb081ce08e137f803f3"
SCALAR_LITERALS = "929c3807d4fe6b0b9625c7678691658ed4d6d56ff1ae9ffd1eef906566e14c16"
CORE_02 = "04997f621ae3aa4905620c5281371bdcf03bf8fc1dc400ddfda26de896e77e82"
RELEASE_001 = "dbe98b33ae19c9fbf9d240b849e532adbd1aff3bee2c1bbe97b895fe4fd9e77a"
# Replay may use the pinned pre-threshold inventory for its original plan only.
ARCHIVED = "35fdbd204ca7b0b7ced4997fbbcb1e19de79be915875c94ebcabf871a2fa0f3e"


def validate(data, timed, hardware, *, archived=False):
    if data["timed"] is not timed or data["hardware"] is not hardware:
        raise ValueError("wrong catalog profile")
    expected = index(data["entries"])
    signature = contract(data["entries"])
    old_device_surface = archived and signature not in {CUDA_REALTIME, BEFORE_INDEXED_WORDS, BEFORE_SCHEDULING}
    deferred = set() if hardware else (BASE_DEVICE if old_device_surface else DEVICE)
    active = {}
    for case in data["cases"]:
        labels, samples = case["labels"], case["ns"]
        if not labels or not isinstance(labels, list) or not isinstance(samples, list):
            raise ValueError("empty or malformed catalog scenario")
        single = STARTUP.intersection(labels) or (archived and "Runtime.setup" in labels)
        if single and len(labels) != 1:
            raise ValueError("runtime startup needs a separate process")
        count = (1 if single else REPEATS) if timed else 0
        if len(samples) != count or any(type(x) is not int or x <= 0 for x in samples):
            raise ValueError(f"missing or invalid catalog samples for {labels}")
        for label in labels:
            if not isinstance(label, str) or not label:
                raise ValueError("invalid catalog label")
            if label in active:
                raise ValueError(f"duplicate catalog exercise {label}")
            active[label] = case
    missing = expected - deferred - active.keys()
    extra = active.keys() - (expected - deferred)
    if missing or extra or deferred - expected:
        raise ValueError(f"catalog coverage mismatch, missing {sorted(missing)}, "
                         f"unexpected {sorted(extra)}, unknown device entries {sorted(deferred - expected)}")
    if signature not in ({BEFORE_SCHEDULING, BEFORE_INDEXED_WORDS, CUDA_REALTIME, ARCHIVED, RELEASE_001, CORE_02, SCALAR_LITERALS, BEFORE_REALTIME, CPU_REALTIME} if archived else {REVIEWED}):
        raise ValueError(f"catalog declaration changes need fixture review, found {signature}")
    return active


def save_csv(path, rows):
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)


def describe(data, out, timed, hardware, *, archived=False):
    active = validate(data, timed, hardware, archived=archived)
    cases = []
    for case in data["cases"]:
        ns = case["ns"]
        center = median(ns) if ns else ""
        cases.append(dict(scenario=case["labels"][0], exercises=" ".join(case["labels"]),
                          entries=len(case["labels"]), samples=len(ns), median_ns=center,
                          mad_ns=median(abs(t - center) for t in ns) if len(ns) > 1 else "",
                          min_ns=min(ns) if ns else "", max_ns=max(ns) if ns else ""))
    rows = []
    for e in data["entries"]:
        k = key(e)
        scenario = active[k]["labels"][0] if k in active else ""
        status = ("declaration" if k is None else "requires-device" if not scenario else
                  "checked-and-timed" if timed else "checked")
        rows.append(dict(kind=e["kind"], path=e["path"], exercise=k or "",
                         scenario=scenario, status=status, impl=e["impl"],
                         declaration=" ".join(e["declaration"].split())))
    save_csv(out / "catalog.csv", rows)
    save_csv(out / "scenarios.csv", cases)
    groups = []
    categories = [("Methods", {"method"}), ("Functions", {"fn"}), ("Macros", {"macro"}),
                  ("Constructors and markers", {"struct", "variant"}),
                  ("Constants", {"constant", "associatedconstant"})]
    for group, kinds in categories:
        selected = [r for r in rows if r["kind"] in kinds and r["exercise"]]
        groups.append(dict(group=group, entries=len(selected),
                           checked=sum(bool(r["scenario"]) for r in selected),
                           timed=sum(r["status"] == "checked-and-timed" for r in selected)))
    if sum(g["checked"] for g in groups) != len(active):
        raise ValueError("unclassified catalog exercise")
    return dict(entries=len(rows), groups=groups,
                declarations=sum(r["status"] == "declaration" for r in rows),
                checked=len(active), timed=len(active) if timed else 0, scenarios=len(cases),
                pending=sorted(index(data["entries"]) - active.keys()), contract=contract(data["entries"]),
                hardware=hardware, kinds=dict(Counter(e["kind"] for e in data["entries"])))


def explain(summary):
    pending = summary["pending"]
    count = summary["entries"] - summary["declarations"]
    lines = [
        "## API coverage", "",
        f"The [catalog ledger](catalog.csv) covers {summary['entries']:,} entries. "
        f"{summary['checked']} of {count} executable entries passed in "
        f"{summary['scenarios']} [checked scenarios](scenarios.csv). "
        f"Rustdoc verified the other {summary['declarations']:,} declarations, including "
        "fields, associated types and trait implementation headers.", "",
        "| API | Entries | Checked | Timed |",
        "| --- | ---: | ---: | ---: |",
    ]
    for g in summary["groups"]:
        lines.append(f"| {g['group']} | {g['entries']} | {g['checked']} | {g['timed']} |")
    lines.append("")
    if pending:
        lines += ["**Incomplete hardware coverage.** A visible CUDA device is required for "
                  + ", ".join(f"`{s}`" for s in pending) + ".", ""]
    if summary["timed"]:
        lines += ["Each scenario time in nanoseconds includes its local setup and assertions. "
                  "Shared scenarios have one timing for the whole sequence. After a warmup, "
                  "11 repetitions give the median and median absolute deviation. Each runtime "
                  "installation runs once in a fresh process. Declarations have no call latency.", ""]
    return "\n".join(lines)


def read(directory):
    with gzip.open(directory / ARTIFACT, "rt", encoding="utf-8") as src:
        return json.load(src)


def run(proc, timed, hardware):
    """Check the same public surface on every run, including selected comparisons."""
    if hardware and not proc.features:
        raise ValueError("catalog device probes require CUDA")
    metadata = proc.run("metadata.log", ["cargo", "metadata", *proc.flags, "--no-deps",
                                         "--format-version", "1"])
    target = Path(json.loads(metadata.read_text())["target_directory"])
    # Inventory both optional paths even when only CPU fixtures can run.
    features = [*proc.features, "--features", "realtime"]
    proc.run("rustdoc.log", ["cargo", "doc", *proc.flags, "--features", "cuda,realtime",
                             "--no-deps", "--lib", "-p", "wishbone", "-p", "wishbone-physics"],
             {"RUSTDOCFLAGS": (os.environ.get("RUSTDOCFLAGS", "") + " -D warnings").strip(),
              "WISHBONE_MEASURE": "", "WISHBONE_MEMORY_AUDIT": ""})
    inventory = proc.out / "inventory.json"
    proc.run("catalog-docs.log", [sys.executable, "tools/api_catalog.py", "--check",
                                  "--doc", target / "doc/wishbone", "--inventory", inventory])
    proc.run("physics-docs.log", [sys.executable, "tools/physics_catalog.py", "--check",
                                  "--doc", target / "doc/wishbone_physics"])
    entries = json.loads(inventory.read_text())
    binary = proc.executable("catalog", "bench" if timed else "test",
                             {"WISHBONE_MEASURE": "", "WISHBONE_MEMORY_AUDIT": ""}, features=features)
    env = {"WISHBONE_MEASURE": "", "WISHBONE_MEMORY_AUDIT": ""}
    if not hardware:
        env["CUDA_VISIBLE_DEVICES"] = ""
    flags = (["--timed"] if timed else []) + (["--device"] if hardware else [])
    cases = []
    for name, args in [("catalog-managed.log", ["--managed"]), ("catalog-run.log", [])]:
        output = proc.run(name, [binary, *flags, *args], env)
        cases.extend(parse(output.read_text()))
    data = dict(timed=timed, hardware=hardware, entries=entries, cases=cases)
    validate(data, timed, hardware)
    with (proc.out / ARTIFACT).open("xb") as f, gzip.GzipFile(
            filename="", mode="wb", fileobj=f, mtime=0) as dest:
        dest.write(json.dumps(data, sort_keys=True, allow_nan=False).encode())
    out = proc.out / "catalog"
    out.mkdir()
    stats = describe(read(proc.out), out, timed, hardware)
    write_json(out / "summary.json", stats)
    (out / "README.md").write_text("# Wishbone catalog checks\n\n" + explain(stats), encoding="utf-8")
    proc.info["catalog"] = stats
    proc.save()
    print(explain(stats), flush=True)
    return stats


def standalone():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--checks-only", action="store_true", help="run checked fixtures without timing")
    args = parser.parse_args()
    resources = limits(args)
    proc = Procedure(args, "catalog", resources)
    run(proc, not args.checks_only, args.cuda)
    proc.finish()


if __name__ == "__main__":
    main(standalone)
