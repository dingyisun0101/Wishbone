"""Shared process limits, build metadata and logging for the public commands."""
import hashlib
import json
import os
from pathlib import Path
import platform
import shlex
import shutil
import subprocess
import sys
import time
import tomllib
from datetime import datetime, timezone

ROOT = Path(__file__).resolve().parents[1]
GIB = 1 << 30
MIB = 1 << 20


def common(parser):
    parser.add_argument("--output", type=Path, help="new results directory")
    parser.add_argument("--offline", action="store_true", help="require cached Cargo dependencies")
    parser.add_argument("--cuda", action="store_true", help="build with the CUDA feature")
    parser.add_argument("--workers", type=int, help="maximum worker count (default up to 12)")
    parser.add_argument("--external-limits", action="store_true",
                        help="the caller already caps CPU and RAM for the entire process tree")


def cgroup():
    path = Path("/proc/self/cgroup")
    if path.is_file():
        for row in path.read_text().splitlines():
            if row.startswith("0::"):
                group = Path("/sys/fs/cgroup") / row[3:].lstrip("/")
                if group.is_dir() and ".." not in group.parts:
                    return group
    return None


def read(group, name):
    path = group / name
    return path.read_text().strip() if path.is_file() else None


def available():
    """Read affinity, quota and inherited memory ceilings before entering a scope."""
    cpus = sorted(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else list(
        range(os.cpu_count() or 1))
    capacity = len(cpus)
    memory = None
    if {"SC_PAGE_SIZE", "SC_PHYS_PAGES"} <= set(getattr(os, "sysconf_names", {})):
        pages = os.sysconf("SC_PHYS_PAGES")
        if pages > 0:
            memory = os.sysconf("SC_PAGE_SIZE") * pages
    group = cgroup()
    while group and group.is_relative_to("/sys/fs/cgroup"):
        cpu = read(group, "cpu.max")
        if cpu and not cpu.startswith("max"):
            quota, period = map(int, cpu.split())
            capacity = min(capacity, quota / period)
        limit = read(group, "memory.max")
        if limit and limit != "max":
            memory = min(memory or int(limit), int(limit))
        group = group.parent
    return cpus, capacity, memory


def physical_first(cpus):
    """Prefer distinct physical cores before their SMT siblings on Linux."""
    seen, first, rest = set(), [], []
    for cpu in cpus:
        topology = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        core = read(topology, "thread_siblings_list") or str(cpu)
        (rest if core in seen else first).append(cpu)
        seen.add(core)
    return first + rest


def limits(args):
    cpus, available_cpu, available_ram = available()
    if not args.external_limits:
        if not shutil.which("systemd-run") or not cgroup() or not available_ram:
            raise ValueError("Use a CPU and RAM limited job with --external-limits on this host.")
        ceiling = int(available_cpu * 2 / 5)
        workers = args.workers if args.workers is not None else min(12, ceiling)
        if not 1 <= workers <= ceiling:
            raise ValueError(f"requested {workers} workers, 40% CPU ceiling is {ceiling}")
        ram = (available_ram * 38 // 100 // MIB) * MIB
        selected = physical_first(cpus)[:workers]
        group = ["systemd-run", "--user", "--scope", "--quiet", "--expand-environment=no",
                 "-p", f"CPUQuota={workers * 100}%", "-p", f"MemoryMax={ram}",
                 "-p", "MemorySwapMax=0", "-p", "AllowedCPUs=" + ",".join(map(str, selected))]
        print(f"Limiting process tree to CPUs {selected} and {ram // MIB} MiB", flush=True)
        # User managers may enforce CPUQuota while lacking the cpuset
        # controller. Also bind this process and its descendants explicitly.
        os.sched_setaffinity(0, selected)
        cmd = [*group, sys.executable, *sys.argv, "--external-limits"]
        env = dict(os.environ, WISHBONE_JOB=json.dumps([selected, ram]))
        raise SystemExit(subprocess.call(cmd, env=env))
    automatic = os.environ.pop("WISHBONE_JOB", None)
    if automatic:
        selected, ram = json.loads(automatic)
        if (cpus != sorted(selected) or available_cpu > len(selected)
                or not available_ram or available_ram > ram):
            raise ValueError("CPU affinity or cgroup memory limit was not applied")
    workers = args.workers if args.workers is not None else min(12, int(available_cpu))
    if not 1 <= workers <= available_cpu:
        raise ValueError(f"requested {workers} workers, only {available_cpu:g} available")
    args.workers = workers
    for key in ("WISHBONE_MEASURE", "WB_CONTROL", "WISHBONE_MEMORY_AUDIT"):
        os.environ.pop(key, None)
    os.environ.update(CARGO_INCREMENTAL="0", CARGO_BUILD_JOBS=str(min(6, workers)),
                      CARGO_PROFILE_TEST_DEBUG="0", RAYON_NUM_THREADS=str(workers),
                      OPENBLAS_NUM_THREADS="1", OMP_NUM_THREADS="1", MKL_NUM_THREADS="1",
                      BLIS_NUM_THREADS="1", VECLIB_MAXIMUM_THREADS="1", NUMEXPR_NUM_THREADS="1")
    return dict(affinity=cpus, cpu_capacity=available_cpu, ram_bytes=available_ram,
                workers=workers)


def usage():
    group = cgroup()
    if not group:
        return {}
    return {key: read(group, key) for key in
            ("cpu.max", "cpu.stat", "memory.max", "memory.peak", "memory.events",
             "memory.swap.max", "cpuset.cpus.effective")}


def digest(path):
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def describe(*command):
    try:
        return subprocess.check_output(command, cwd=ROOT, text=True, stderr=subprocess.DEVNULL,
                                       timeout=15).strip()
    except (OSError, subprocess.SubprocessError):
        return None


def write_json(path, data):
    path.write_text(json.dumps(data, sort_keys=True, indent=2, allow_nan=False) + "\n",
                    encoding="utf-8")


def stamp():
    return datetime.now(timezone.utc).strftime("%Y%m%d-%H%M%S-%fZ")


class Procedure:
    def __init__(self, args, kind, resources):
        self.out = (args.output or ROOT / "target" / kind / stamp()).resolve()
        self.out.mkdir(parents=True, exist_ok=False)
        print(f"Results in {self.out}", flush=True)
        self.flags = ["--locked"] + (["--offline"] if args.offline else [])
        self.features = ["--features", "cuda"] if args.cuda else []
        keys = ("RUSTFLAGS", "CARGO_ENCODED_RUSTFLAGS", "RUSTDOCFLAGS", "RUSTUP_TOOLCHAIN",
                "CUDA_VISIBLE_DEVICES", "CARGO_BUILD_JOBS", "RAYON_NUM_THREADS", "OMP_NUM_THREADS",
                "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "CARGO_PROFILE_TEST_DEBUG",
                "CARGO_INCREMENTAL", "WISHBONE_MEASURE", "WISHBONE_MEMORY_AUDIT")
        version = tomllib.loads((ROOT / "Cargo.toml").read_text())["package"]["version"]
        self.info = dict(package=version, started=stamp(), kind=kind, revision=describe("git", "rev-parse", "HEAD"),
                         changes=describe("git", "status", "--porcelain"),
                         cargo=describe("cargo", "-V"), rustc=describe("rustc", "-Vv"),
                         lock_sha256=digest(ROOT / "Cargo.lock"), platform=platform.platform(),
                         cpu=describe("lscpu"), python=sys.version, limits=resources,
                         cuda=args.cuda, invocation=sys.argv, commands=[],
                         environment={k: os.environ.get(k) for k in keys})
        if args.cuda:
            self.info["nvidia"] = describe("nvidia-smi", "--query-gpu=name,driver_version,memory.total",
                                           "--format=csv")
        self.save()

    def save(self):
        self.info["resources"] = usage()
        write_json(self.out / "environment.json", self.info)

    def run(self, name, command, env=None):
        command = list(map(str, command))
        print(f"[{name}] {shlex.join(command)}", flush=True)
        path = self.out / name
        start = time.monotonic()
        with path.open("xb") as log:
            result = subprocess.run(command, cwd=ROOT, env={**os.environ, **(env or {})},
                                    stdout=log, stderr=subprocess.STDOUT)
        self.info["commands"].append(dict(command=command, log=name, environment=env or {},
                                          seconds=time.monotonic() - start, status=result.returncode))
        self.save()
        if result.returncode:
            print(path.read_text(errors="replace")[-2400:], file=sys.stderr)
            raise ValueError(f"{name} failed ({result.returncode}), see {path}")
        return path

    def executable(self, name, profile, env=None, *, features=None):
        if features is None:
            features = self.features
        log = "build.log" if name == "compare" else name + "-build.log"
        path = self.run(log, ["cargo", profile, *self.flags, *features,
                              "--bench", name, "--no-run", "--message-format=json"], env)
        programs = []
        for line in path.read_text().splitlines():
            if line.startswith("{"):
                msg = json.loads(line)
                if (msg["reason"] == "compiler-artifact" and msg["target"]["name"] == name
                        and msg.get("executable") and "bench" in msg["target"]["kind"]):
                    programs.append(Path(msg["executable"]))
        if len(programs) != 1:
            raise ValueError(f"Cargo must return exactly one {name} executable")
        binary, = programs
        key = "executable_sha256" if name == "compare" else name + "_sha256"
        self.info[key] = digest(binary)
        return binary

    def driver(self):
        binary = self.executable("compare", "bench")
        checks = self.run("checks.txt", [binary, "--check"]).read_text().splitlines()
        if not checks or any(not s.startswith("checked ") for s in checks):
            raise ValueError("missing correctness checks")
        self.info["checks"] = len(checks)
        self.save()
        return binary

    def finish(self):
        self.info["finished"] = stamp()
        self.save()


def main(function):
    try:
        function()
    except (ValueError, KeyError, TypeError, OSError, subprocess.SubprocessError) as error:
        sys.exit(f"Error — {error}")
