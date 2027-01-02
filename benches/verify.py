"""Run the locked Wishbone checks, including the untimed comparison driver."""
import argparse
import json
import catalog
import re
import sys

from procedure import GIB, Procedure, common, limits, main, write_json


def suite_counts(log):
    totals = [0, 0, 0]
    for match in re.finditer(r"test result: ok\. (\d+) passed; (\d+) failed; (\d+) ignored;", log):
        totals = [n + int(m) for n, m in zip(totals, match.groups(), strict=True)]
    if totals[0] == 0 or totals[1] != 0:
        raise ValueError("missing successful test results")
    return dict(zip(("passed", "failed", "ignored"), totals, strict=True))


def check_sources(p):
    p.run("python.log", [sys.executable, "-m", "unittest", "discover", "-s", "benches", "-v"])
    p.run("fmt.log", ["cargo", "fmt", "--all", "--check"])
    p.run("user-docs.log", [sys.executable, "tools/user_docs.py", "--check"])


def verify():
    parser = argparse.ArgumentParser(description=__doc__)
    common(parser)
    parser.add_argument("--hardware", action="store_true",
                        help="include CUDA builds, the mixed example, GPU tests and device probes")
    args = parser.parse_args()
    args.cuda |= args.hardware
    resources = limits(args)
    if args.workers < 2:
        parser.error("the worker tests require at least two admitted CPUs")
    if args.hardware and (args.workers < 4 or (resources["ram_bytes"] or 0) <= 8 * GIB):
        parser.error("device tests need at least four CPUs and more than 8 GiB of job RAM")
    p = Procedure(args, "checks", resources)
    suites = {}

    def tests(name, flags, extra=(), env=None):
        log = p.run(name + ".log", ["cargo", "test", *p.flags, *flags, "--",
                                    "--test-threads=1", *extra], env)
        suites[name] = suite_counts(log.read_text())
        print(name, suites[name], flush=True)

    check_sources(p)
    memo_args = (["--offline"] if args.offline else []) + (["--hardware"] if args.hardware else [])
    memo_log = p.run("memos.log", [sys.executable, "tools/test_memos.py", *memo_args])
    suites["memos"] = suite_counts(memo_log.read_text())
    p.run("clippy.log", ["cargo", "clippy", *p.flags, "--all-targets", "--", "-D", "warnings"])
    tests("cpu", ["--no-fail-fast"])
    rt = ["--features", "realtime", *p.features]
    p.run("clippy-realtime.log", ["cargo", "clippy", *p.flags, *rt, "--all-targets", "--", "-D", "warnings"])
    tests("realtime", [*rt, "--lib", "--test", "realtime", "--test", "realtime_managed"],
          env={"CUDA_VISIBLE_DEVICES": ""})
    tests("realtime-doc", [*rt, "--doc", "realtime"])
    tests("physics", ["-p", "wishbone-physics", "--no-fail-fast"])
    if args.cuda:
        workspace = ["--workspace", *p.features]
        p.run("clippy-cuda.log", ["cargo", "clippy", *p.flags, *workspace,
                                  "--all-targets", "--", "-D", "warnings"])
        tests("cuda-hidden", [*workspace, "--no-fail-fast"], env={"CUDA_VISIBLE_DEVICES": ""})
    if args.hardware:
        p.run("mixed.log", ["cargo", "run", *p.flags, *p.features, "--example", "mixed"])
        tests("hardware", [*p.features, "--tests"], ["--ignored", "--nocapture"])
        tests("hardware-realtime", [*rt, "--test", "realtime_cuda", "--test", "realtime_cuda_managed"],
              ["--ignored", "--nocapture"])
        tests("physics-hardware", [*p.features, "-p", "wishbone-physics", "--test", "models"],
              ["--ignored", "--nocapture"])
        tests("probes", ["--release", "-p", "wishbone-cuda", "--lib"], ["--ignored", "--nocapture"])
    coverage = catalog.run(p, timed=False, hardware=args.hardware)
    p.driver()
    summary = dict(suites=suites, comparison_checks=p.info["checks"], hardware=args.hardware,
                   catalog=coverage)
    write_json(p.out / "summary.json", summary)
    p.finish()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main(verify)
