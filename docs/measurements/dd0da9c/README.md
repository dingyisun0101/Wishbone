# Runtime, logging and CPU scheduling

Wishbone [dd0da9c](https://github.com/dingyisun0101/Wishbone/tree/dd0da9c2ce60cb9be53a533ad31a18ad758fc535) · [Timing report](report/README.md) · [Verification](verification/summary.json) · [API coverage](report/catalog.csv)

**Keep 0.0.1 on hold.** Of 63 cases, four passed all three limits with full summaries, 37 failed at least one and 22 remain inconclusive. With the new critical-only default, six passed, 34 failed and 23 remain inconclusive. All 21 small cases failed the overall execution limit at both thresholds.

## Logging cost

[Runtime configuration](../../contracts/api/runtime.md#logging-threshold) defaults to `SUMMARY` at `CRITICAL`. A successful request skips publication and the closing timer read. Admission, policy checks, the start time needed to report failures and the numerical operation still cost time. At `IMPORTANT`, the runtime also records layout changes, resource waits, schedule trials and emulated arithmetic. At `NORMAL`, every observed operation contributes to the totals.

The [acceptance test](../../contracts/release.md#sustained-performance) continues to measure full summaries. The [default comparison](report/critical.csv) uses the same fixed references. The [paired costs](report/paired.csv) compare process medians within each block. The interval for each ratio comes from resampling the four complete blocks. A passing median alone cannot establish a pass.

| Threshold | Case size | Passed all three | Failed one or more | Inconclusive |
| --- | --- | ---: | ---: | ---: |
| Normal | Small | 0 | 21 | 0 |
| Normal | Medium | 2 | 12 | 7 |
| Normal | Large | 2 | 4 | 15 |
| Critical | Small | 0 | 21 | 0 |
| Critical | Medium | 4 | 9 | 8 |
| Critical | Large | 2 | 4 | 15 |

Critical-only logging reduced the median automatic time in 45 of 63 cases. Across the 21 small cases the median relative reduction was 12.5%. On the large graph query, the fixed CPU path took 0.180 µs with logging off. With critical-only logging the median paired difference was 107 ns per query. The query reads four components, so even small per-call costs matter. Those counters are deliberately absent for successful critical-only series.

## Sustained calculations

Times are median µs per recurring step. The [earlier run](../12ed997/README.md) used full summaries. This campaign also changed caller placement, warmup and the ordering of controls. Treat differences between revisions as descriptive. The independent column gives the fastest measured reference outside Wishbone in this campaign.

| Case | Earlier full | Current full | Critical only | Independent | Independent µs |
| --- | ---: | ---: | ---: | --- | ---: |
| Particle step, medium | 66.17 | 19.08 | 18.32 | Rust | 13.36 |
| Particle step, large | 291.93 | 96.29 | 95.88 | Rust | 235.12 |
| Sparse products, large | 22.39 | 13.56 | 8.95 | Rust stencil | 13.71 |
| Componentwise addition, large | 36.45 | 13.19 | 13.21 | Rust | 142.52 |
| Explicit field update, large | 10.69 | 11.24 | 11.17 | Rust | 13.91 |
| Stencil, large | 3.96 | 4.17 | 4.12 | Rust | 13.85 |
| Convolution, large | 3.96 | 4.12 | 4.31 | Rust | 13.79 |
| Graph query, large | 0.507 | 0.442 | 0.284 | Rust | 19.270 |

The particle path now schedules whole rows and fixed reduction tiles on one compact team. Long regular sparse products can overwrite two retired outputs while preserving the summation order within each row. Both buffers remain charged to the memory budget. The [worker regression test](../../../src/workers.rs) checks that a caller pinned after startup cannot restrict the lazy team to that one CPU.

The large field and stencil medians increased slightly from the earlier run. Both still completed sooner than the independent Rust loop. The overall criterion includes fixed Wishbone as a reference. The large field passed that criterion at full logging. Its dispatch and collection intervals crossed their limits. Large sum and dot product failed the overall criterion at both settings. For medium addition the [trial ledger](report/trials.csv) records 56 exploratory requests with 317,509 ns of measured excess time, including 173,506 ns above their projected budget. The runtime charged these costs during the actual workload.

## Medium matrix products

Medium real and complex F64 matrix products varied considerably across fresh processes. The original full-summary real product had a median of 25.33 µs. Its second block had a median of 1,925.49 µs. The independent `faer` implementation also had slow samples. We kept every sample, including those from the slow blocks.

Two additional [eight-worker](medium/8/report/README.md) and [twelve-worker](medium/12/report/README.md) comparisons used the same executable and the same hardware limits. Each used four blocks of eleven samples per configuration. They do not enter the main campaign's ratios.

| Panel | Real, full | Real, critical | Complex, full | Complex, critical |
| --- | ---: | ---: | ---: | ---: |
| Primary, 12 workers | 25.33 | 25.38 | 127.74 | 98.81 |
| Repeat, 8 workers | 30.41 | 32.80 | 55.93 | 53.63 |
| Repeat, 12 workers | 78.39 | 109.27 | 75.49 | 62.51 |

Eight workers produced steadier automatic block medians in this check. The panels ran at different times, so the measurements cannot isolate worker count as the cause. No global eight-worker limit was applied. The updated placement estimate charges a smaller CPU dispatch cost for modest real F64 products. Its performance advantage remains unverified.

## Catalog and checks

The [verification run](verification/summary.json) and [timed ledger](report/catalog.csv) covered all 821 executable entries in 464 scenarios and verified 1,361 static declarations. Each [scenario timing](report/scenarios.csv) covers that complete scenario. The comparison driver checked 174 combinations before timing. Formatting, Clippy and all [20 Python tests](verification/python.log.gz) passed.

| Suite | Passed | Failed | Skipped |
| --- | ---: | ---: | ---: |
| [CPU](verification/cpu.log.gz) | 104 | 0 | 0 |
| [CUDA compiled, devices hidden](verification/cuda-hidden.log.gz) | 129 | 0 | 18 |
| [Hardware tests](verification/hardware.log.gz) | 8 | 0 | 0 |
| [CUDA probes](verification/probes.log.gz) | 10 | 0 | 0 |

The [mixed example](verification/mixed.log.gz) ran a matrix–vector product on the GPU and scalar multiplication on the CPU. The second GPU product reused its inputs without a second upload.

## Reproduction

Follow the [standard procedure](../../../benches/README.md). The [environment](environment.json) records the compiler, library configuration and CPU mask. Each job ran in a Linux scope limited to 12 of 32 logical CPUs, 11 GiB RAM and zero swap. The RTX 4090 allocation admitted 88 of 128 streaming multiprocessors with an 8 GiB numerical VRAM ceiling. The main scope's [usage record](usage.txt) gives the peak memory in bytes on the first line followed by CPU accounting.

The primary run used 2,940 matched processes and 172 diagnostics. It placed the caller on CPU 0 for recurring work after the first validated step. A separate 15 ms warmup reduced sensitivity to the CPU's idle frequency. Each small case used at least 1,001 steps. See [block distributions](report/spread.csv) and [per-operation times](report/operations.csv).

From the repository root, regenerate a report from the [frozen inputs](hashes.json) with the following command. The same procedure works for `medium/8` and `medium/12` using separate output directories.

```sh
python3 benches/report.py docs/measurements/dd0da9c --output target/replay-dd0da9c
```
