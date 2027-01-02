# Wishbone 0.0.6, wishbone-cuda 0.0.6 and Wishbone Physics 0.0.5

**Published on crates.io.** Of the 21 [sustained comparisons](report/README.md#sustained-performance), 21 passed, 0 failed and 0 remained inconclusive. The [release criterion](../../contracts/release.md#sustained-performance) requires an unrounded upper endpoint of at most 1.10 for every large workload.

## What changed

[Managed task statistics](../../contracts/api/runtime.md#managed-task-grants) now reject comparisons between independent grants, including two with the same settings and equal counters. The [regression](../../../tests/execution_scope.rs) checks that retained snapshots can be compared after the grant releases its reservation. The [device test](../../../tests/managed_device.rs) verifies that reserving a GPU starts with an empty history and one successful multiplication records one GPU request.

Real scalars can return their native Rust value through `native()` without starting a runtime. Readback preserves the original dtype and bit pattern. The indexed random API borrows a stream through `indexed(step, namespace)`. A caller can fill a slice with `fill` and address a retry through `word` under the same mapping. Tests cover partial blocks, bounds, reserved namespaces, and agreement with existing typed draws.

The [CPU access study](access/README.md) checked every generated word against the typed API before timing. On one worker, irregular reads of 65,539 words took 12.54 ns per word with one indexed handle per batch and 404.29 ns with one typed scalar per word. Filling an existing buffer took 4.11 ns per word, compared with 15.93 ns for vector construction and last-element readback. Neither indexed path requested a Rust heap allocation in the separate counts. These measurements include preparing the handle for each batch.

This campaign retains the [ordered batched matrix–vector kernel](../d4c3415/README.md). The [hardware test](../../../tests/cuda_driver.rs) checks seven row lengths, mapped host page reuse and a second operation on the device result.

The [backend probe](vector-probe.csv) used 513 real F64 matrices of size 48 × 49, each acting on its own vector. It alternated the two implementations and checked every result against an integer calculation. Across nine rounds of 19 calls, the median round time per call was 24.87 µs for the ordered kernel and 28.78 µs for cuBLAS, including pinned readback. The kernel was faster in 9 of nine rounds. The release comparison below includes the full object API and runtime.

The table tracks six workloads from the earlier campaigns and any additional unresolved cases. Each interval compares automatic Wishbone time with the fastest eligible independent implementation. Times are in µs per completed recurring step in the new campaign. [All results](report/README.md) use the same plan and schedules as the preceding study.

| Workload | `d4c3415` ratio [95% interval] | Current ratio [95% interval] | Wishbone | Reference | Current result |
| --- | ---: | ---: | ---: | ---: | --- |
| Field update | 1.510 [0.869, 2.708] | 0.894 [0.890, 0.899] | 11.88 | 13.30 | passed |
| Sparse update | 0.856 [0.570, 1.222] | 0.655 [0.652, 0.659] | 8.81 | 13.47 | passed |
| Batched matrix product, F64 | 0.704 [0.622, 0.834] | 0.711 [0.695, 0.725] | 134.04 | 188.45 | passed |
| Batched matrix-vector product, F64 | 0.872 [0.849, 0.879] | 0.906 [0.881, 0.913] | 26.29 | 29.02 | passed |
| Dot product | 0.884 [0.822, 0.886] | 0.901 [0.830, 0.947] | 17.44 | 19.36 | passed |
| Dense matrix product, F32 | 1.033 [1.013, 1.068] | 1.017 [1.015, 1.018] | 67.28 | 66.16 | passed |

The [optimization comparisons](report/critical.csv) also include fixed Wishbone implementations and smaller workloads. At the default logging threshold, 30 passed, 31 failed and 2 remained inconclusive. With normal logging, 27 passed, 33 failed and 3 remained inconclusive.

## Measurement conditions

The [measured revision](https://github.com/dingyisun0101/Wishbone/commit/9fb244418cf14bd7ef5734fce89079ef8d2cc24c) ran on an i9-13900KF and one RTX 4090 with 12 logical CPUs, 11,915 MiB of host memory and a 70% GPU limit. The [preflight](preflight.csv) waited for a minute averaging at most one busy logical CPU and 5% GPU. The [host log](host.csv) samples CPU use every ten seconds, including setup and diagnostics. Subtracting study usage from total activity gives an estimated median of 0.02 other busy logical CPUs with a peak of 0.28. These observations cannot isolate the cause of a timing difference. All four blocks, 2,940 timed processes and 172 diagnostics were retained.

## Verification and distribution

[All four host configurations](https://github.com/dingyisun0101/Wishbone/actions/runs/53291037336) passed. The [hardware run](verification.json) reports 122 default tests, 37 real-time checks, 2 real-time documentation tests, 4 physics tests, 151 tests with devices hidden, 12 hardware integration tests, 10 backend probes and 18 guide examples. Counts overlap. All 174 workload checks passed. The campaign checked and timed all 915 callable [catalog entries](report/catalog.csv) and verified 1,648 declarations.

The [three packages](archives.json) contain MITNA-1.1.471, third-party notices and the exact cross-crate pins. The normalized manifests preserve each package’s five search keywords and categories. The workspace dry run produced matching archives. All 63 linked package paths resolved. An [independent consumer](consumer.rs.txt) ran with defaults, `realtime`, `cuda` and `cuda,realtime` against the extracted packages. Both CPU dependency trees excluded CUDA. A fresh consumer also resolved the published versions directly from crates.io. Downloaded archives matched the dry runs byte for byte.

## Prepared CUDA latency

Each mode completed three runs of 4,096 steps. Times are in µs. The [measurements](latency.csv) separate submission from completion. The illustrative 1 ms threshold gives no deadline guarantee.

| Readback | Median of p50 | Largest p99 | Maximum | Late | Busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 88.60 | 135.45 | 206.16 | 0 | 0 |
| `selected` | 16.84 | 25.23 | 91.80 | 0 | 0 |
| `selected_shared` | 190.46 | 198.85 | 769.66 | 0 | 0 |

## Replay

From the repository root, run `python3 benches/report.py docs/measurements/9fb2444 --output target/replay-9fb2444` and compare with the [saved report](report/README.md). See the [verification and benchmarking procedure](../../../benches/README.md) for a new run. The [qualification record](qualification.json) identifies the source and checks.
