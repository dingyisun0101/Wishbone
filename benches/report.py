"""Recompute the matched report from saved records without Cargo or a GPU."""
import argparse
from collections import Counter, defaultdict
import json
from math import isclose
from pathlib import Path
from statistics import median, quantiles
from tempfile import TemporaryDirectory

import catalog
from campaign import SIZES, STEPS, SUSTAINED, diagnostics, plan, matched_schedule, valid_sizes
from matched import audit, main as analyze
from procedure import ROOT, digest, main, stamp, write_json
from release_gate import METRICS, margins, records, require, table, trial_rows, verify_run
from summarize import save


def load(directory):
    def data(name):
        return json.loads((directory / name).read_text(encoding="utf-8"))

    hashes = data("hashes.json")
    settings = data("plan.json")
    required = {"plan.json", "environment.json", "checks.txt", "results.manifest.json",
                "results.jsonl.gz", catalog.ARTIFACT}
    if settings["diagnostics"]:
        required.update({"diagnostics.manifest.json", "diagnostics.jsonl.gz"})
    if data("environment.json").get("physics"):
        required.add("physics.csv")
    require(set(hashes) == required, "incorrect evidence file list")
    for name in sorted(required):
        require(hashes[name] == digest(directory / name), f"checksum mismatch in {name}")
    environment = data("environment.json")
    workers = settings["workers"]
    cases, sizes = settings["cases"], settings["sizes"]
    require(cases and sizes and set(cases) <= set(STEPS) and valid_sizes(cases, sizes)
            and len(set(cases)) == len(cases) and len(set(sizes)) == len(sizes)
            and workers == environment["limits"]["workers"] and workers >= 1
            and settings == plan(cases, sizes, workers, not environment["cuda"],
                                 settings["diagnostics"], paired_logging="paired_logging" in settings,
                                 sustained="sustained" in settings), "inconsistent plan")
    checks = (directory / "checks.txt").read_text().splitlines()
    require(environment["finished"] and len(checks) == environment["checks"] > 0
            and all(line.startswith("checked ") for line in checks)
            and all(c["status"] == 0 for c in environment["commands"]), "checks failed or incomplete")
    if "checkpoint" in cases:
        require("checked Checkpoint Rust [13]" in checks and
                any(c["log"] == "interop.log" for c in environment["commands"]),
                "missing independent checkpoint validation")
    schedules = {"results": matched_schedule(settings)}
    if settings["diagnostics"]:
        schedules["diagnostics"] = [[kind, cmd] for kind, cmd in diagnostics(settings)]
    for label, expected in schedules.items():
        require(data(label + ".manifest.json") == expected, f"wrong {label} schedule")
    return settings, environment, schedules


def checked(directory, name, expected, settings, env):
    ram = env["limits"]["ram_bytes"] or float("inf")
    # Archives before the package field use the reviewed numerical inventory.
    legacy = "0.0.2" if env.get("catalog", {}).get("contract") == catalog.CORE_02 else "0.0.1"
    package = env.get("package", legacy)
    callers = set()
    for (block, cmd), row in zip(expected, records(directory, name), strict=True):
        if settings.get("paired_logging"):
            callers.add(row.get("caller_cpu"))
            require(len(callers) == 1 and "caller_cpu" in row, "inconsistent caller placement")
            require("minimum_severity" in row, "missing severity control")
            require(row.get("caller_warmup_ns", 0) >= 15_000_000, "missing caller warmup")
        require(row["block"] == block, f"unexpected {name} block order")
        verify_run(row, cmd, cpu_only=settings["cpu_only"], historical=False, ram=ram, package=package)
        for sample in row["samples"]:
            require(sample["setup_ns"] >= 0 and sample["first_ns"] > 0, "missing setup or first use")
            if row["backend"] == "Wishbone":
                require(all(0 <= sample[key] <= row["wishbone_peak_payload_bytes"]
                            for key in ("payload_live_bytes", "payload_after_drop_bytes")),
                        "invalid payload accounting")
        yield row


def extra_rows(rows, plans):
    for row in rows:
        _, case, _, backend, workers, steps, _, stats = row["arguments"]
        samples = row["samples"]
        peak = row["wishbone_peak_payload_bytes"]
        yield dict(study=row["block"], case=case, mode=backend, workers=workers, steps=steps,
                   collection=stats, audit_workers=(row["audit"] or {}).get("workers", ""),
                   plan_matches=(audit(row) == plans[case] if row["block"] == "trace" else ""),
                   recurring_us=row["median_recurring_ns"] / int(steps) / 1000,
                   peak_payload_bytes=peak, peak_rss_bytes=row["peak_rss_bytes"],
                   retained_first=samples[0]["payload_after_drop_bytes"],
                   retained_last=samples[-1]["payload_after_drop_bytes"],
                   changes=max(s["operations"]["layout_changes"] for s in samples),
                   wait_ns=max(s["operations"]["memory_wait_ns"] for s in samples))


def spread(runs):
    """Retain every series when describing per-step dispersion."""
    for (case, size, backend, workers, mode), blocks in runs.items():
        values = [v for series in blocks for v in series]
        q = quantiles(values, n=100, method="inclusive")
        center = median(values)
        yield dict(case=case, size=size, backend=backend, workers=workers, collection=mode,
                   samples=len(values), p05_us=q[4], p25_us=q[24], median_us=center,
                   p75_us=q[74], p95_us=q[94], mad_us=median(abs(v-center) for v in values),
                   first_series_us=median(b[0] for b in blocks),
                   later_series_us=median(v for b in blocks for v in b[1:]),
                   **{f"block_{i}_us": median(b) for i, b in enumerate(blocks)})


def sustained_results(summary, critical, profiles):
    """Assess the shipping configuration against independent implementations.

    The complete-block intervals come from matched.assess, which chooses the
    fastest independent reference again in each resample. Never substitute
    the full-summary time or the internal fixed-plan ratio for this metric.
    """
    settings = summary["settings"]
    size = SUSTAINED["size"]
    limit = SUSTAINED["limit"]
    metric = SUSTAINED["reference"]
    automatic = {p["case"]: float(p["recurring_us"]) for p in profiles
                 if p["size"] == size and p["backend"] == "automatic"
                 and p["collection"] == SUSTAINED["mode"]}
    comparisons = {r["case"]: r for r in summary["rows"] if r["size"] == size}
    cases = {}
    for row in critical:
        if row["size"] != size:
            continue
        case = row["case"]
        require(case in comparisons and case not in cases, "unexpected sustained comparison")
        reference = comparisons[case]
        ratio, low, high = (float(row[key]) for key in
                            (metric, metric + "_low", metric + "_high"))
        require(case in automatic and isclose(automatic[case] / reference["independent_us"], ratio),
                "inconsistent sustained timing")
        status = "passed" if high <= limit else "failed" if low > limit else "unverified"
        cases[case] = dict(automatic_us=automatic[case], reference_us=reference["independent_us"],
                           reference=reference["independent"], workers=reference["independent_workers"],
                           ratio=ratio, low=low, high=high, status=status)
    expected = set(settings["cases"]) if size in settings["sizes"] else set()
    require(set(cases) == expected, "missing sustained comparison")
    counts = Counter(r["status"] for r in cases.values())
    planned = "sustained" in settings
    complete = (planned and summary["clean"] and bool(summary["revision"])
                and not settings["cpu_only"] and settings["diagnostics"]
                and set(settings["sizes"]) == set(SIZES) and set(cases) == set(STEPS))
    # A focused or retrospective replay can identify a failure, but it
    # cannot qualify a release candidate even if every selected case passes.
    status = "failed" if counts["failed"] else "unverified"
    if complete and counts["passed"] == len(STEPS):
        status = "passed"
    return dict(**SUSTAINED, planned=planned, complete=complete, status=status,
                counts=dict(counts), cases=cases)


def summarize(directory, out, *, sustained=False):
    settings, env, schedules = load(directory)
    if sustained:
        require(settings.get("paired_logging"), "sustained comparison requires critical-only profiles")
    evidence = catalog.read(directory)
    coverage = catalog.describe(evidence, out, timed=True, hardware=env["cuda"],
                                archived="paired_logging" not in settings or catalog.contract(evidence["entries"]) in {catalog.RELEASE_001, catalog.CORE_02, catalog.SCALAR_LITERALS, catalog.BEFORE_REALTIME, catalog.CPU_REALTIME, catalog.CUDA_REALTIME, catalog.BEFORE_INDEXED_WORDS, catalog.BEFORE_SCHEDULING})
    require(coverage == env["catalog"], "catalog summary mismatch")
    automatic = defaultdict(list)
    operations = defaultdict(list)
    runs = defaultdict(list)
    row_caller = None
    for row in checked(directory, "results", schedules["results"], settings, env):
        row_caller = row.get("caller_cpu")
        _, case, size, backend, workers, steps, _, mode = row["arguments"]
        runs[case, size, backend, workers, mode].append(
            [s["recurring_ns"] / (int(steps) * 1000) for s in row["samples"]])
        if backend == "automatic" and mode == "summary":
            for sample in row["samples"]:
                ops = sample["operations"]
                automatic[case, size].append(ops)
                for name, duration in ops["elapsed_by_operation_ns"].items():
                    operations[case, size, name].append(duration / int(steps) / 1000)
    analyze(directory / "results.jsonl.gz", directory / "results.manifest.json", out,
            independent=True)
    save(out / "spread.csv", list(spread(runs)))
    comparisons = {(r["case"], r["size"]): r for r in table(out / "comparisons.csv")}
    matched = table(out / "matched.csv")
    save(out / "margins.csv", list(margins(out, matched)))
    save(out / "trials.csv", list(trial_rows(automatic)))
    if operations:
        save(out / "operations.csv", [
            dict(case=c, size=s, operation=n, observations=len(values), median_us=median(values))
            for (c, s, n), values in operations.items()])
    diagnostic = []
    if settings["diagnostics"]:
        plans = {m["case"]: m["plan"] for m in matched if m["size"] == "large"}
        extra = checked(directory, "diagnostics", schedules["diagnostics"], settings, env)
        diagnostic = list(extra_rows(extra, plans))
        save(out / "diagnostics.csv", diagnostic)
    rows = []
    for m in matched:
        c = comparisons[m["case"], m["size"]]
        row = dict(case=m["case"], size=m["size"], automatic_us=float(c["automatic_us"]),
                   fastest=c["fastest"], workers=int(c["workers"]), fastest_us=float(c["fastest_us"]),
                   independent=c["direct"], independent_workers=int(c["direct_workers"]),
                   independent_us=float(c["direct_us"]), to_independent=float(c["ratio_to_direct"]),
                   independent_low=float(m["independent_low"]),
                   independent_high=float(m["independent_high"]), plans=int(m["fingerprints"]))
        for k in METRICS:
            row[k] = dict(ratio=float(m[k]), low=float(m[k + "_low"]), high=float(m[k + "_high"]),
                          status=m[k + "_status"])
        rows.append(row)
    counts = {k: dict(Counter(r[k]["status"] for r in rows)) for k in METRICS}
    result = dict(revision=env["revision"], clean=env["changes"] == "", settings=settings,
                checks=env["checks"], processes=len(schedules["results"]), counts=counts,
                diagnostics=len(diagnostic), rows=rows, catalog=coverage)
    if settings.get("paired_logging"):
        critical = table(out / "critical.csv")
        result["critical_counts"] = {
            k:dict(Counter(r[k+"_status"] for r in critical)) for k in METRICS
        }
        result["caller_cpu"] = row_caller
        if sustained or "sustained" in settings:
            result["sustained"] = sustained_results(result, critical, table(out / "profiles.csv"))
    if env.get("physics"):
        result["physics"] = physics_results(directory / "physics.csv")
    return result


def physics_results(path):
    rows = {}
    for row in table(path):
        name = row["scenario"]
        values = {key: int(row[key]) for key in ("repeats", "min_ns", "median_ns", "max_ns")}
        require(name not in rows and values["repeats"] == 11 and
                0 < values["min_ns"] <= values["median_ns"] <= values["max_ns"],
                "invalid physics measurements")
        rows[name] = values
    require(set(rows) == {"mechanics", "integrators", "fields", "stochastic", "network", "discrete"},
            "missing physics scenarios")
    return rows


def sustained_section(result):
    """Keep the release timing decision distinct from the optimization targets."""
    lines = ["## Sustained performance", ""]
    if not result["planned"]:
        lines.extend(["Retrospective assessment of an earlier campaign. The original report is unchanged.", ""])
    if not result["complete"]:
        lines.extend(["This run cannot establish a release timing pass. Qualification needs a clean, "
                      "predeclared CPU and CUDA campaign with every workload, size and diagnostic.", ""])
    if not result["cases"]:
        return lines + ["No large workloads were measured.", ""]
    counts = result["counts"]
    lines.extend([f"**Timing outcome — {result['status']}.** {counts.get('passed', 0)} passed, "
                  f"{counts.get('failed', 0)} failed and {counts.get('unverified', 0)} unverified.",
                  "", "Each large workload uses automatic placement with critical-only summaries. "
                  f"The entire interval must be at or below {result['limit']:.2f} times the fastest "
                  "eligible independent implementation. Decisions use unrounded endpoints.", "",
                  "| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | "
                  "Ratio [interval] | Outcome |",
                  "| --- | ---: | --- | ---: | ---: | --- |"])
    for case, r in result["cases"].items():
        lines.append(f"| {case} | {r['automatic_us']:.5g} | {r['reference']} ({r['workers']}) | "
                     f"{r['reference_us']:.5g} | {r['ratio']:.4f} "
                     f"[{r['low']:.4f}, {r['high']:.4f}] | {r['status']} |")
    return lines + [""]


def markdown(summary):
    settings = summary["settings"]
    mode = "CPU only" if settings["cpu_only"] else "CPU and CUDA"
    version = summary["revision"] or "unknown"
    dirty = "" if summary["clean"] else " (working tree changed or unavailable)"
    lines = ["# Wishbone benchmark report", "",
             f"Revision `{version}`{dirty}. {mode}, up to {settings['workers']} CPU workers.",
             f"{summary['checks']} correctness checks, {summary['processes']} timed processes "
             f"and {summary['diagnostics']} separate diagnostic processes.", "",
             catalog.explain(summary["catalog"]),
             "## Matched workloads", "",
             "Each workload time is a median in µs per completed recurring step. Each profile has "
             "four fresh processes with 11 samples each. See [profiles](profiles.csv) for "
             "setup, cold first use, throughput, memory and transfers. The [sample distribution]"
             "(spread.csv) shows percentiles, median absolute deviation and individual block medians.", "",
             *(sustained_section(summary["sustained"]) if "sustained" in summary else []),
             "## Optimization targets" if "sustained" in summary else "## Timing criteria", "",
             "| Criterion | Maximum ratio | Passed | Failed | Unverified |",
             "| --- | ---: | ---: | ---: | ---: |"]
    for k, limit in zip(METRICS, (1.10, 1.05, 1.02), strict=True):
        c = summary["counts"][k]
        lines.append(f"| {k.title()} | {limit:.2f} | {c.get('passed', 0)} | "
                     f"{c.get('failed', 0)} | {c.get('unverified', 0)} |")
    if "critical_counts" in summary:
        cpu = summary["caller_cpu"]
        lines.extend(["", "The table above keeps full operation summaries for comparison with earlier runs. "
                     "The shipping default records critical requests only. Both use the same fixed references "
                     "and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).",
                     "", "The caller used " + (f"CPU {cpu}." if cpu is not None else "the inherited processor mask."),
                     "", "| Default criterion | Maximum ratio | Passed | Failed | Unverified |",
                     "| --- | ---: | ---: | ---: | ---: |"])
        for k, limit in zip(METRICS, (1.10, 1.05, 1.02), strict=True):
            c = summary["critical_counts"][k]
            lines.append(f"| {k.title()} | {limit:.2f} | {c.get('passed',0)} | "
                         f"{c.get('failed',0)} | {c.get('unverified',0)} |")
        lines.extend(["", "The workload table below uses full operation summaries."])
    lines.extend(["", "Overall compares automatic execution with summary collection against "
                  "the fastest eligible fixed implementation, including fixed Wishbone. "
                  "The independent column excludes Wishbone. A ratio below one favors automatic "
                  "execution. Dispatch compares fixed CPU with the checked direct path. Collection "
                  "compares fixed CPU with and without summary statistics.", "",
                  "Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples "
                  "of four complete blocks. Each resample selects the fastest reference again. "
                  "A pass requires the entire interval at or below the limit. A failure requires "
                  "the entire interval above it. Different fixed plans leave overhead unverified.", "",
                  "These results apply only to the selected profiles. Release qualification "
                  "also requires correctness, resource and stability evidence.", "",
                  "## Recurring performance", "",
                  "| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] "
                  "| Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |",
                  "| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |"])
    for r in summary["rows"]:
        o = r["overall"]
        lines.append(f"| {r['case']} | {r['size']} | {r['automatic_us']:.4g} | "
                     f"{r['fastest']} ({r['workers']}) | {r['fastest_us']:.4g} | "
                     f"{o['ratio']:.3f} [{o['low']:.3f}, {o['high']:.3f}] | {o['status']} | "
                     f"{r['independent']} ({r['independent_workers']}) | "
                     f"{r['independent_us']:.4g} | {r['to_independent']:.3f} "
                     f"[{r['independent_low']:.3f}, {r['independent_high']:.3f}] |")
    lines.extend(["", "## Overhead", "",
                  "| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |",
                  "| --- | --- | --- | --- | --- | --- |"])
    for r in summary["rows"]:
        line = f"| {r['case']} | {r['size']} |"
        for key in ("dispatch", "collection"):
            x = r[key]
            line += f" {x['ratio']:.3f} [{x['low']:.3f}, {x['high']:.3f}] | {x['status']} |"
        lines.append(line)
    if "physics" in summary:
        lines.extend(["", "## Physics scenarios", "",
                      "CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.",
                      "", "| Scenario | Median (µs) | Min (µs) | Max (µs) |", "| --- | ---: | ---: | ---: |"])
        for name, m in summary["physics"].items():
            lines.append(f"| {name} | {m['median_ns']/1000:.3f} | {m['min_ns']/1000:.3f} | {m['max_ns']/1000:.3f} |")
    lines.extend(["", "[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · "
                  "[Timing margins](margins.csv) · [Exploration](trials.csv) · "
                  "[Machine-readable summary](summary.json)"])
    if summary["diagnostics"]:
        lines.append("· [Worker, trace and stability measurements](diagnostics.csv)")
    return "\n".join(lines) + "\n"


def generate(directory, output, *, sustained=False):
    output.parent.mkdir(parents=True, exist_ok=True)
    if output.exists():
        raise FileExistsError(output)
    with TemporaryDirectory(dir=output.parent) as work:
        staging = Path(work)
        summary = summarize(directory, staging, sustained=sustained)
        write_json(staging / "summary.json", summary)
        (staging / "README.md").write_text(markdown(summary), encoding="utf-8")
        output.mkdir()
        for file in staging.iterdir():
            file.rename(output / file.name)
    if "sustained" in summary:
        timing = summary["sustained"]
        print("Sustained performance", timing["status"], timing["counts"])
    print("Report", output / "README.md")


def replay():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path, help="evidence directory produced by benchmark.py")
    parser.add_argument("--output", type=Path, default=ROOT / "target" / "reports" / stamp())
    parser.add_argument("--sustained", action="store_true",
                        help="also assess a pre-policy campaign that measured critical-only logging")
    args = parser.parse_args()
    generate(args.directory, args.output, sustained=args.sustained)


if __name__ == "__main__":
    main(replay)
