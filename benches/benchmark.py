"""Run a checked, matched Wishbone campaign and produce the report in one command."""
import argparse
import gzip
import os
import shutil

import campaign
import catalog
from campaign import FIELD, SIZES, diagnostics, plan, matched_schedule, valid_sizes
from procedure import GIB, Procedure, common, digest, limits, main, write_json


def compress(raw):
    target = raw.with_suffix(raw.suffix + ".gz")
    with raw.open("rb") as source, target.open("xb") as f, gzip.GzipFile(
            filename="", fileobj=f, mode="wb", mtime=0) as output:
        shutil.copyfileobj(source, output)
    return target


def physics(proc):
    log = proc.run("physics-bench.log", ["cargo", "bench", *proc.flags, *proc.features,
                   "-p", "wishbone-physics", "--bench", "models"],
                   {"WISHBONE_MEASURE": "", "WISHBONE_MEMORY_AUDIT": ""})
    header = "scenario,repeats,median_ns,min_ns,max_ns"
    output = log.read_text().splitlines()
    start = output.index(header)
    (proc.out / "physics.csv").write_text("\n".join(output[start:start + 7]) + "\n")
    proc.info["physics"] = True


def benchmark():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    suite = parser.add_mutually_exclusive_group()
    suite.add_argument("--suite", choices=("field", "all"), default="field")
    suite.add_argument("--cases", nargs="+", choices=campaign.STEPS)
    parser.add_argument("--sizes", nargs="+", default=SIZES, help="small, medium, large or rows=N for 1D fields and sparse")
    parser.add_argument("--diagnostics", action="store_true",
                        help="also measure worker scaling, trace and sustained memory use")
    args = parser.parse_args()
    cases = args.cases or (FIELD if args.suite == "field" else list(campaign.STEPS))
    if len(set(cases)) != len(cases) or len(set(args.sizes)) != len(args.sizes):
        parser.error("select each case and size once")
    if not valid_sizes(cases, args.sizes):
        parser.error("expected small, medium, large or rows=3 through rows=2097152 for sparse or fields")
    if args.diagnostics and "large" not in args.sizes:
        parser.error("--diagnostics requires the large size")
    resources = limits(args)
    if args.cuda and (resources["ram_bytes"] or 0) <= 8 * GIB:
        parser.error("GPU profiles reserve 8 GiB of RAM and require a larger job limit")
    try:
        from report import generate
    except ModuleNotFoundError as error:
        if error.name == "numpy":
            parser.error("install the Python packages in benches/requirements.txt")
        raise
    os.environ.update(WISHBONE_MEASURE="1", WISHBONE_MEMORY_AUDIT="1")
    if not args.cuda:
        os.environ["CUDA_VISIBLE_DEVICES"] = ""
    proc = Procedure(args, "benchmarks", resources)
    settings = plan(cases, args.sizes, args.workers, not args.cuda, args.diagnostics)
    manifest = matched_schedule(settings)
    extra = list(diagnostics(settings))
    out = proc.out
    write_json(out / "plan.json", settings)
    write_json(out / "results.manifest.json", manifest)
    if extra:
        write_json(out / "diagnostics.manifest.json", extra)
    print(f"Scheduled {len(manifest)} matched and {len(extra)} diagnostic processes", flush=True)
    catalog.run(proc, timed=True, hardware=args.cuda)
    physics(proc)
    if "checkpoint" in cases:
        proc.run("interop.log", ["cargo", "test", *proc.flags, *proc.features,
                                 "--test", "checkpoint_reference", "--", "--test-threads=1"])
    binary = proc.driver()
    artifacts = ["plan.json", "environment.json", "checks.txt", catalog.ARTIFACT, "physics.csv"]
    for label, entries in [("results", manifest), ("diagnostics", extra)]:
        if not entries:
            continue
        raw = out / f"{label}.jsonl"
        campaign.run(binary, raw, entries)
        artifacts.extend([f"{label}.manifest.json", compress(raw).name])
    if digest(binary) != proc.info["executable_sha256"]:
        raise ValueError("comparison executable changed during campaign")
    proc.finish()
    write_json(out / "hashes.json", {name: digest(out / name) for name in artifacts})
    generate(out, out / "report")


if __name__ == "__main__":
    main(benchmark)
