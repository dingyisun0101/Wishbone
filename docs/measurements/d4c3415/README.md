# Wishbone 0.0.6, wishbone-cuda 0.0.6 and Wishbone Physics 0.0.5

**Publication withheld. The release requires all 21 workloads to pass together.** Of the 21 [sustained comparisons](report/README.md#sustained-performance), 17 passed, 0 failed and 4 remained inconclusive. The [release criterion](../../contracts/release.md#sustained-performance) requires an unrounded upper endpoint of at most 1.10 for every large workload.

## What changed

In the [preceding confirmation](../e53811f/README.md), batched F64 matrix–vector multiplication had an upper endpoint of 1.181. For moderate row lengths Wishbone can now evaluate each row in order, keep the result on the GPU and write the same value to a mapped host page. The [hardware test](../../../tests/cuda_driver.rs) checks the output bits at seven row lengths with nonintegral data, page reuse and a second operation consuming the device result. Separate multiplication and addition preserve the rounding of the ordered path. The independent library profile still calls cuBLAS.

The [backend probe](vector-probe.csv) used 513 real F64 matrices of size 48 × 49, each acting on its own vector. It alternated the two implementations and checked every result against an integer calculation. Across nine rounds of 19 calls, the median round time per call was 24.92 µs for the ordered kernel and 29.06 µs for cuBLAS, including pinned readback. The kernel was faster in 8 of nine rounds. The release comparison below includes the full object API and runtime.

The table tracks six workloads with previously inconclusive results and any additional unresolved cases. Each interval compares automatic Wishbone time with the fastest eligible independent implementation. Times are in µs per completed recurring step in the new campaign. [All results](report/README.md) use the same plan and schedules as the preceding study.

| Workload | `e53811f` ratio [95% interval] | Current ratio [95% interval] | Wishbone | Reference | Current result |
| --- | ---: | ---: | ---: | ---: | --- |
| Field update | 0.850 [0.801, 0.857] | 1.510 [0.869, 2.708] | 23.97 | 15.88 | unverified |
| Sparse update | 0.656 [0.647, 0.937] | 0.856 [0.570, 1.222] | 15.40 | 17.99 | unverified |
| Batched matrix product, F64 | 0.703 [0.680, 0.728] | 0.704 [0.622, 0.834] | 173.29 | 246.00 | passed |
| Batched matrix-vector product, F64 | 0.954 [0.908, 1.181] | 0.872 [0.849, 0.879] | 26.36 | 30.23 | passed |
| Dot product | 0.876 [0.823, 0.880] | 0.884 [0.822, 0.886] | 17.55 | 19.86 | passed |
| Dense matrix product, F32 | 1.017 [1.007, 1.023] | 1.033 [1.013, 1.068] | 67.16 | 65.00 | passed |
| add | 0.124 [0.122, 0.500] | 0.290 [0.103, 1.130] | 44.55 | 153.60 | unverified |
| particles | 0.493 [0.486, 0.515] | 1.215 [0.489, 1.480] | 287.24 | 236.40 | unverified |

The [optimization comparisons](report/critical.csv) also include fixed Wishbone implementations and smaller workloads. At the default logging threshold, 20 passed, 32 failed and 11 remained inconclusive. With normal logging, 17 passed, 32 failed and 14 remained inconclusive.

## Measurement conditions

The [measured revision](https://github.com/dingyisun0101/Wishbone/commit/d4c341590abe2e59f4e8a86025a905032853f9db) ran on an i9-13900KF and one RTX 4090 with 12 logical CPUs, 11,915 MiB of host memory and a 70% GPU limit. The [preflight](preflight.csv) waited for a minute averaging at most 3.5 busy logical CPUs and 12% GPU. The [host log](host.csv) samples CPU use every ten seconds, including setup and diagnostics. Subtracting study usage from total activity gives an estimated median of 5.12 other busy logical CPUs with a peak of 18.27. These observations cannot isolate the cause of a timing difference. All four blocks, 2,940 timed processes and 172 diagnostics were retained.

## Verification and distribution

[All four host configurations](https://github.com/dingyisun0101/Wishbone/actions/runs/53280158636) passed. The [hardware run](verification.json) reports 120 default tests, 37 real-time checks, 2 real-time documentation tests, 4 physics tests, 149 tests with devices hidden, 12 hardware integration tests, 10 backend probes and 15 guide examples. Counts overlap. All 174 workload checks passed. The campaign checked and timed all 911 callable [catalog entries](report/catalog.csv) and verified 1,647 declarations.

The [three packages](archives.json) contain MITNA-1.1.471, third-party notices and the exact cross-crate pins. The normalized manifests preserve each package’s five search keywords and categories. The workspace dry run produced matching archives. All 63 linked package paths resolved. An [independent consumer](consumer.rs.txt) ran with defaults, `realtime`, `cuda` and `cuda,realtime` against the extracted packages. Both CPU dependency trees excluded CUDA. Registry verification remains pending publication.

## Prepared CUDA latency

Each mode completed three runs of 4,096 steps. Times are in µs. The [measurements](latency.csv) separate submission from completion. The illustrative 1 ms threshold gives no deadline guarantee.

| Readback | Median of p50 | Largest p99 | Maximum | Late | Busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 88.85 | 142.61 | 390.13 | 0 | 0 |
| `selected` | 17.09 | 25.86 | 80.63 | 0 | 0 |
| `selected_shared` | 191.32 | 208.31 | 744.69 | 0 | 0 |

## Replay

From the repository root, run `python3 benches/report.py docs/measurements/d4c3415 --output target/replay-d4c3415` and compare with the [saved report](report/README.md). See the [verification and benchmarking procedure](../../../benches/README.md) for a new run. The [qualification record](qualification.json) identifies the source and checks.
