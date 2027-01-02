# Reproduce Wishbone checks and benchmarks

Run the commands below from the repository root. Each command creates a new directory under `target` and prints its location. Supply `--output PATH` for a stable name. Use a fresh path for every run. Existing directories are never overwritten.

## Choose a profile

| Purpose | Command |
| --- | --- |
| Intermediate development, CPU | `python3 benches/fast.py` |
| Intermediate development, including physical CUDA | `python3 benches/fast.py --cuda` |
| Full verification and benchmarking, CPU | `python3 benches/verify.py && python3 benches/benchmark.py --suite all --diagnostics` |
| Full verification and benchmarking, including physical CUDA | `python3 benches/verify.py --hardware && python3 benches/benchmark.py --suite all --cuda --diagnostics` |

### Five-minute development profile

Use **one** fast command per change. The 300-second budget includes compilation, tests, measurements and reporting. Reuse the Cargo cache between edits. A cold build, downloads or a busy build directory can consume the budget. Add `--offline` when the dependencies are cached.

With cached dependencies on a 12-worker Linux allocation, the CPU run took 145 seconds and the physical CUDA run on an RTX 4090 took 166 seconds. Both rebuilt Wishbone and the comparison driver. These figures measure development turnaround on that host.

The fast command checks Python, formatting and package guides, then runs the Wishbone and Wishbone Physics library and integration tests in one build with real-time support. With `--cuda` it first hides the device for host tests, then runs the hardware tests on the visible device. Both modes check the [API catalogs](#cover-the-public-api), time every available numerical fixture and all six physics scenarios, and run the comparison driver's correctness checks. CPU runs list the pending device entries.

Each of the 21 large workloads runs once in automatic mode with critical logging and once with the Rust reference. The order alternates between workloads. Each process takes three samples of eleven repeated steps. The field references use the requested worker count. Other Rust references use one worker.

Read `status.json` in the printed directory under `target/fast` first. A timeout stops the process tree, records `incomplete` and returns exit code 124. A failed check returns a nonzero code. Only a passed run has usable development results. Inspect `summary.json` for coverage and `timings.csv` for medians in microseconds. Setup and first use are separate from recurring time per step. A ratio above one means that automatic execution took longer per step than that Rust reference. Logs, raw samples, catalog details and hardware settings stay in `run/`.

Use these short samples to spot changes worth investigating. The [full procedure](#check-a-checkout) also checks the feature combinations, Clippy, memo examples, doctests and backend probes, then measures multiple sizes, implementations and repeated blocks. Only the [full release procedure](../docs/contracts/release.md#evidence-for-a-release) can establish readiness. Run the [prepared CUDA latency trials](#prepared-cuda-latency) separately for real-time evaluation.

## Prerequisites

- Use a recent stable Rust toolchain with Rust 2024 support, rustfmt and Clippy. The build uses `Cargo.lock`. The native dependencies of `rug` need a C toolchain, GNU Make and the usual GMP build tools. For cached builds add `--offline`. Otherwise allow Cargo to fetch the locked dependencies.
- Use Python 3.11 or newer with NumPy and Beautiful Soup. Use the Rust version in the [catalog guide](../docs/catalog/README.md#regenerate-and-check-the-catalog) to reproduce rustdoc exactly. Run `python3 -m pip install -r benches/requirements.txt` inside a virtual environment. The report command needs only Python, NumPy, the scripts and the saved evidence.
- The automatic resource limiter uses Linux, cgroup v2 and a user systemd manager with delegated CPU and memory controllers. It reserves at most 40% of effective CPU capacity and 38% of RAM, disables swap for the job and chooses distinct physical cores first. The default ceiling is 12 workers. Lower it with `--workers N`. The [benchmark plan](../docs/contracts/benchmark-plan.md#b1-freeze-the-comparison) gives the resource rules.
- In a batch job, container or other environment **already limited as a group**, pass `--external-limits` and specify `--workers N` within that allocation. This flag delegates enforcement to the launcher. Include the compiler, Python, tests, worker threads and child processes in the same allocation. Leave capacity for other workloads. Use a quiet machine for measurements. The parallel test suite needs at least two available CPUs.
- Device measurements require an NVIDIA driver, a GPU supporting the requested partition, NVRTC, cuBLAS, cuSPARSE and cuFFT discoverable by the loader, and room for the configured 8 GiB host and device budgets plus driver overhead. Use `CUDA_VISIBLE_DEVICES` to expose the intended device. Set the dynamic library search path before launching if necessary. Device tests need at least four CPUs. A CPU-only measurement builds without CUDA. Required GPU work must succeed when requested.

## Continuous verification

The [verification workflow](../.github/workflows/verification.yml) runs the locked workspace on Linux with default, real-time, CUDA and combined features. Host jobs hide CUDA. The combined job also runs the Python tests, examples and catalog checks. Hardware tests remain distinct from hosted checks.

To repeat physical qualification, use an isolated Linux runner with the `wishbone-gpu` label, the pinned Rust toolchain, Python dependencies and the CUDA libraries above. Provision CPU and memory limits for the entire runner, including the benchmark. Enable the repository variable `WISHBONE_GPU_RUNNER` only on a provisioned repository and manually select the hardware input on `main`. The workflow never schedules the physical job on pull requests. Keep the runner isolated from production data and credentials.

For a portability claim, repeat on a second independently configured host at the same Git revision with a clean tree. Keep the verification summary, catalog, three latency CSVs, compiler version, device and driver, resource limits and deadline for each host. Check scientific assertions and completed counts before comparing timings. Report each host separately. A missing host, skipped device exercise or late step must remain visible.

## Check a checkout

Verification checks all three package guides against the repository READMEs. It runs the Rust examples in the READMEs and user memos in separate processes. The destination memo runs as one example with shared inputs and checks for its expected errors. The [GPU placement](../docs/readme/cuda/setup.md#verify-placement) and [prepared CUDA](../docs/readme/cuda/realtime.md) examples run with `--hardware`. To repeat just these checks, run `python3 tools/user_docs.py --check` and `python3 tools/test_memos.py`. Append `--hardware` to the second command on an admitted GPU host.

```sh
python3 benches/verify.py
```

This runs the Python tests, formatting, Clippy with warnings denied, the Rust tests and doctests, rustdoc with warnings denied, the catalog fixtures and the optimized comparison driver's untimed correctness checks. Inspect `summary.json`, `environment.json` and the individual logs in `target/checks`.

- `python3 benches/verify.py --cuda` adds CUDA-enabled Clippy and workspace tests with devices hidden. This checks the feature build on a host without running the hardware suite.
- `python3 benches/verify.py --hardware` also runs the mixed execution example, ignored hardware tests and lower-level release probes. Suite counts overlap across builds. Record each total separately.

## Cover the public API

The standard test and benchmark commands always run the [catalog fixtures](catalog/main.rs), even when you select one workload or size. Use `verify.py --hardware` and `benchmark.py --cuda` for complete coverage. For a quick, standalone catalog run, use either of these commands.

```sh
python3 benches/catalog.py --cuda --checks-only
python3 benches/catalog.py --cuda
```

Omit `--cuda` for the portable subset. Without hardware, 16 entries stay explicitly pending. Five cover device handles and placement. Eleven cover prepared GPU submission, observation and readback. The device procedure requires a real handle and fails if none is available. It uses the CPU for ordinary fixture arithmetic. The separate hardware tests and workload comparisons exercise CUDA kernels.

1. Compile rustdoc, regenerate the public inventory in memory and compare every generated catalog page to the checkout. Record each declaration with its module path, receiver bounds and full signature. Each declaration must match the reviewed inventory.
2. Compile and run a downstream Rust program using only the public API. Treat each method overload, trait method, free function, macro path, public tuple or unit constructor, payload variant constructor and constant as a separate exercise. Some share a fixture, such as a projection followed by reconstruction. Check numerical answers, identity, error behavior or deterministic replay as appropriate. The two runtime installation paths require separate processes.
3. Join each exercise to exactly one successful scenario. A missing, repeated or unexpected exercise fails the procedure. Inspect `catalog/catalog.csv` for the complete ledger, `catalog/scenarios.csv` for the checked groups and `catalog/summary.json` for totals and pending entries. Static declarations such as trait implementation headers and fields undergo a signature check. They have no independent execution time.

The declaration inventory includes `cuda,realtime`. The portable fixtures enable `realtime` for prepared maps, stencils and convolutions. Two hardware scenarios cover asynchronous completion and selective observation. The ordinary comparison driver keeps its selected features. For the first-call allocation check and grant isolation tests alone, run `cargo test --locked --features realtime --test realtime --test realtime_managed`. Neither the allocation counter nor a catalog timing establishes a deadline bound.

The [reviewed hardware run](../docs/measurements/525bded/README.md) checks 911 executable numerical entries in 477 scenarios plus 1,647 declarations. The physics catalog separately checks 31 model declarations and maps 60 methods to six scenarios. A test run records no durations. A benchmark uses the release profile with one warmup and eleven observations in the same process. It reports the median, median absolute deviation and range of each complete scenario in nanoseconds. Each runtime installation has one cold observation. Scenario times include local fixture construction and validation. Use them to investigate regressions in the same sequence. For sustained throughput or a comparison with native code, use the matched workloads below.

When an API changes, update the [catalog](../docs/catalog/README.md#regenerate-and-check-the-catalog) and fixtures together. Run `python3 tools/api_catalog.py --check --inventory target/catalog.json` after rustdoc. Inspect the inventory and the changed [exercise mapping](catalog.py). Update the reviewed digest only after checking the declaration changes and the exercised receivers. Re-run both standard procedures. An unmatched call, an ambiguous overload, a stale digest or an incomplete sample series blocks a complete report.

## Prepared CUDA latency

On a [configured CUDA host](../docs/readme/cuda/setup.md) with SM partition support, run

```sh
cargo test --locked --features cuda,realtime --test realtime_cuda --test realtime_cuda_managed -- --ignored --test-threads=1
WISHBONE_DEADLINE_NS=1000000 cargo bench --locked --features cuda,realtime --bench realtime_cuda > realtime.csv
```

The benchmark requests four CPU workers, 512 MiB each of host and device numerical memory, one GPU and at most 70% of its SMs. It runs 4,096 back-to-back attempts per case on a 65,536-component real F64 field. Each accepted update alternates the left boundary value and averages the two neighbors. Component two must change on every step and exactly match an independent CPU recurrence prepared before timing. A busy submission retries the same input on the next attempt. Final download checks both the last probe and an unchanged distant component. Compare full readback, a single probe and the same probe with a competing 262,144-component GPU map. The competitor completes one warmup before sampling. `competing_steps` includes that warmup.

`setup_ns` covers preparation and optional observation selection. `device_bytes` is the increase in Wishbone device allocation. `submit` measures the caller’s handoff. `step` spans the component write, submission, polling and result read. All times use the host clock. For successful attempts, report the first sample, nearest-rank percentiles, maximum and count strictly over the supplied budget. Count `Busy` separately. The default 1 ms budget is illustrative. The benchmark checks caller heap activity and aborts on unexpected errors. It does not simulate a periodic scheduler or establish a deadline guarantee.

## Measure a workload

Start with the four field workloads on the CPU. This command builds the instrumented driver, checks the reference results, runs the scheduled profiles and writes the report.

```sh
python3 benches/benchmark.py --output target/field-cpu
```

For the complete set of 21 workloads, including the independent checkpoint reference and separate diagnostics, run the following on a CUDA host.

```sh
python3 benches/benchmark.py --suite all --cuda --diagnostics --output target/full-device
```

The matched campaign has 2,940 fresh processes with more than one CPU worker and CUDA enabled. The 172 diagnostic processes are separate. The schedule shrinks when only one CPU worker is available or CUDA is omitted. A run with fewer eligible profiles applies only to those profiles.

For a focused measurement use `--cases` and `--sizes`. For example, the following compares the explicit slice calculation and the local expression under load.

```sh
python3 benches/benchmark.py --cases field stencil --sizes large --diagnostics
```

The standard matched campaign measures two logging thresholds. `summary` and `trace` select `NORMAL` for full diagnostic coverage. `critical` uses `SUMMARY` at the default `CRITICAL` threshold. The two additional controls run both fixed CPU and automatic placement at that threshold. Successful critical-only series have no operation counters to report. Empty cells are intentional. The [0.0.1 timing decision](../docs/contracts/release.md#sustained-performance) uses automatic placement at `CRITICAL` for the 21 standard large workloads. The three optimization ratios are reported for both thresholds.

Keep dispatch and logging controls adjacent in each block. Reverse profile order on alternating blocks. Small workloads use at least 1,001 timed steps to reduce sensitivity to timer and scheduler noise. On Linux with readable frequency data, the driver selects the first allowed CPU with the highest maximum frequency for the submitting thread after the first validated step. A 15 ms warmup on the submitting thread reduces sensitivity to CPU frequency scaling. It executes no workload steps and its duration appears separately as `caller_warmup_ns`. Workers retain their own scheduling policies. The recorded `caller_cpu` is null when placement is unavailable. Replay checks that caller placement is consistent.

Each timed profile runs in a fresh process. The same fixed number of steps runs for all profiles of a case. The four blocks alternate profile order. Every process retains 11 samples, including slow first series. Each sample starts with fresh inputs, measures setup and a first step, checks the result, measures the complete recurring loop, then checks the final result. Read the [driver](support/runner.rs), [schedule](campaign.py) and [benchmark protocol](../docs/contracts/benchmark-plan.md#prospective-matched-campaign) for details.

For an additional field length, use `--cases field stencil --sizes rows=65541`. Custom lengths from 3 to 2,097,152 entries are separate from the prescribed comparison.

The field fixtures have 9, 8,195 and 131,075 entries. Each recurring sample performs 401 updates. `field` adds two overlapping views, multiplies by one half and writes the interior back. `stencil` expresses the same sum followed by multiplication as one local formula. `convolution` multiplies each neighbor before summing. Both endpoints remain fixed. `map` is a pointwise reflection. Keep these rows separate when comparing implementations. The [reference loops](support/models.rs) verify the full field.

## Read and reproduce the report

Open `report/README.md` in the results directory. The sustained performance table compares automatic Wishbone at the default logging threshold against the fastest complete [independent implementation](../docs/contracts/release.md#sustained-performance). A ratio below one favors Wishbone. Each large workload passes when the upper endpoint of its interval is at most 1.10. A lower endpoint above 1.10 fails. An interval crossing the limit leaves that workload unverified.

Read `sustained.status` in `report/summary.json` for the timing outcome. Only a clean, predeclared CPU and CUDA run with every workload, size and diagnostic can pass. A focused run can identify failures. The command exit status tells you whether report generation succeeded. Check correctness, reproducibility, storage and memory separately.

The optimization tables include fixed Wishbone among the eligible overall references. Their dispatch and collection targets track overhead at every size. They do not gate 0.0.1.

| File in `report/` | What it contains |
| --- | --- |
| `summary.json` | Run scope, API coverage, the sustained decision and per-case optimization results |
| `catalog.csv` | Every catalog entry with its declaration, exercise, scenario and coverage status |
| `scenarios.csv` | Complete scenario timings and the exercises that share each measurement |
| `profiles.csv` | Setup, first use, per-step medians, throughput, block range, memory and transfers by configuration |
| `spread.csv` | Inclusive 5th, 25th, 50th, 75th and 95th percentiles, median absolute deviation, first and later series, and four block medians |
| `comparisons.csv` | Fastest fixed and independent implementations, startup differences and recovery steps |
| `matched.csv` | All three timing ratios, resampling intervals and fixed-plan fingerprints |
| `critical.csv` | Default logging results. The `large` rows and `independent` ratio and interval supply the sustained decision. |
| `paired.csv` | Signed differences between the matching control medians in each block, in ns per step |
| `margins.csv` | Remaining time budget in nanoseconds per step. Negative values exceed the limit. |
| `operations.csv` | Median elapsed time per named operation per step with automatic execution. Nested times can overlap. |
| `trials.csv` | Initial and recurring exploration counts, excess time, overruns and memory waits |
| `diagnostics.csv` | Optional worker scaling, trace, stability and retained-memory measurements |

For a second calculation of the report, use the checkout that generated the evidence. The following works without CUDA or Cargo.

```sh
python3 benches/report.py target/field-cpu --output target/field-replay
diff -ru target/field-cpu/report target/field-replay
```

Preserve `hashes.json` and every file listed in it. These include the selected plan, exact profile order, check results, environment, compressed catalog evidence and compressed JSON Lines. The uncompressed transcripts and build logs are useful for diagnosis. The compressed records are sufficient for replay. The hashes detect changes against the recorded inventory. Keep the inventory with a trusted revision. The replay checks catalog declarations and scenario coverage, schedule completeness, control identity, sample counts, timings, plan audits and resource observations. Missing or inconsistent runs must be repeated in a new directory. Keep the failed run for diagnosis.

For comparisons across revisions, preserve the same affinity, worker count, device, thread settings, Rust flags and backend selection. `environment.json` records the checkout, working-tree status, compiler, lockfile and binary digests, CPU, command log and available cgroup observations. Save the installed CUDA library versions separately when the loader cannot identify them. A dirty checkout is exploratory. Publish evidence from a clean commit and keep every required size, including failed or inconclusive comparisons.

Replaying an old campaign preserves its original report by default. To apply the current timing rule retrospectively to an archive with paired logging, run the following from the current checkout.

```sh
python3 benches/report.py docs/measurements/dd0da9c --sustained --output target/sustained-dd0da9c
```

This generates a separate assessment and leaves the archived evidence intact. Retrospective results cannot qualify a release. The [earlier release replay](../docs/measurements/bc755dd/README.md) has its own pinned manifest and command.

## Physics models

In this workspace the normal verification command runs the physics integration tests, rustdoc example and catalog check. Hardware verification also exercises the chain integrators and nearest-image network batch on an admitted NVIDIA device. Install the cuFFT runtime alongside the other CUDA libraries for hardware verification.

The standard benchmark runs six checked model scenarios and stores the raw summaries in `physics.csv`. The report includes medians and ranges for the 11 post-warmup samples of each scenario. Each timing includes construction and assertions. These are end-to-end CPU regression measurements. They do not enter the matched performance decision.

Regenerate the [physics catalog](../physics/docs/catalog.md) with `cargo doc --no-deps --lib -p wishbone-physics --features cuda` followed by `python3 tools/physics_catalog.py`. The generator rejects methods without a scenario mapping. The standard checks run with `--check` and reject stale documentation. The [integration tests](../physics/tests/models.rs) and [model benchmark](../physics/benches/models.rs) share scenario implementations.
