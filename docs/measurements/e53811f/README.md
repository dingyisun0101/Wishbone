# Wishbone 0.0.6, wishbone-cuda 0.0.6 and Wishbone Physics 0.0.5

**Publication withheld. The release requires all 21 workloads to pass together.** In the [confirmation](report/README.md#sustained-performance), 20 workloads passed. Only the batched F64 matrix-vector product was inconclusive. Its median was 30.81 µs against 32.29 µs for pinned cuBLAS, but the interval extended to 1.181. The [release criterion](../../contracts/release.md#sustained-performance) is an unrounded upper endpoint of at most 1.10 for every large workload.

The [first run](initial/report/README.md) passed 20 of 21. Field updates took 11.90 µs against 15.10 µs for Rust, a ratio of 0.788 with an interval of 0.771–1.352. Its automatic block medians were 14.21, 22.59, 11.83 and 11.83 µs. After the host became quieter, the confirmation repeated the entire schedule using the same binaries. Each campaign stands on its own. No slow blocks were replaced or removed.

## What changed

A wide managed grant could index past the fixed array of streaming partitions. The runtime now carries the task binding into the compact pool. A 12-thread regression test checks every updated component and the next grant. Sweeps use up to five pool workers and can also use the caller. Independent tiles can still use the full grant. Dense batched products reuse storage after its last owner releases it. CUDA can queue a pinned output transfer on the producing stream before waiting for completion.

The table covers the six workloads that were inconclusive in either [earlier run](../3584410/README.md) and any additional unresolved cases. Each cell gives the ratio of automatic Wishbone time to the fastest eligible independent implementation and its 95% interval. The campaigns used the same [plan](plan.json) and process schedules. Host contention can differ across runs.

| Workload | `3584410` confirmation | First run | Confirmation | Confirmation result |
| --- | ---: | ---: | ---: | --- |
| Field update | 1.180 [0.741, 1.218] | 0.788 [0.771, 1.352] | 0.850 [0.801, 0.857] | passed |
| Sparse update | 0.597 [0.558, 0.840] | 0.638 [0.613, 0.842] | 0.656 [0.647, 0.937] | passed |
| Batched matrix product, F64 | 0.973 [0.892, 1.130] | 0.716 [0.685, 0.722] | 0.703 [0.680, 0.728] | passed |
| Batched matrix-vector product, F64 | 1.099 [1.040, 1.225] | 1.022 [0.850, 1.084] | 0.954 [0.908, 1.181] | unverified |
| Dot product | 0.930 [0.874, 2.142] | 0.871 [0.823, 0.944] | 0.876 [0.823, 0.880] | passed |
| Dense matrix product, F32 | 1.067 [1.020, 1.341] | 1.019 [0.665, 1.028] | 1.017 [1.007, 1.023] | passed |

The [optimization comparisons](report/critical.csv) also include fixed Wishbone implementations and smaller workloads. At the default logging threshold, 25 passed, 31 failed and 7 were inconclusive. With normal logging, 26 passed, 34 failed and 3 were inconclusive.

## Measurement conditions

The [measured revision](https://github.com/dingyisun0101/Wishbone/commit/e53811f77cf562108616de3b170eb384b5396321) ran on an i9-13900KF and one RTX 4090 with 12 logical CPUs, 11,915 MiB of host memory and a 70% GPU limit. The [first preflight](initial/preflight.csv) waited for a minute averaging at most 3.5 busy logical CPUs and 12% GPU. The [confirmation preflight](preflight.csv) required at most one busy logical CPU and 5% GPU over a minute. The [first log](initial/host.csv) and [confirmation log](host.csv) sample CPU use every ten seconds, including setup and diagnostics. Subtracting study usage from total activity gives an estimated median of 2.39 other busy logical CPUs in the first run and 0.08 in the confirmation. The largest observations were 20.70 and 7.76. These measurements cannot isolate the cause of a timing difference. Each campaign kept all four blocks, 2,940 timed processes and 172 diagnostics.

The [pinned-memory test](../../../tests/cuda.rs) now runs before any other products populate the host buffer pool. In the original order, a one-byte budget reduction released 78,464 bytes of reusable space. The isolated test first confirms that the only live input occupies 65,544 bytes. It requires the runtime to retain both the source and the serialized output, accept 131,088 bytes and reject 131,087 bytes.

A separate [interleaved diagnostic](paired.csv) on a busy host alternated the previous (`3584410`) and candidate (`126c242`) binaries before the test-only change in four blocks. The median of block medians for F64 batched products fell from 322.52 to 208.68 µs. Dense F32 rose from 63.83 to 69.05 µs. The field median fell from 62.77 to 28.87 µs and the sparse update still exceeded 100 µs in one candidate block. The measurements include scheduling delays. These runs do not determine release status. [Recompute the table](pairs.py) with `python3 pairs.py` from the [raw samples](paired.jsonl.gz).

## Verification and distribution

[All four host configurations](https://github.com/dingyisun0101/Wishbone/actions/runs/53273259214) passed. The [hardware run](verification.json) reports 120 default tests, 37 real-time checks, 2 real-time documentation tests, 4 physics tests, 149 tests with devices hidden, 12 hardware integration tests, 10 backend probes and 15 guide examples. Counts overlap. All 174 workload checks passed. The campaign checked and timed all 911 callable [catalog entries](report/catalog.csv) and verified 1,647 declarations.

The [three packages](archives.json) contain MITNA-1.1.471, third-party notices and the exact cross-crate pins. The normalized manifests preserve each package’s five search keywords and categories. The workspace dry run produced matching archives. All 63 linked package paths resolved. An [independent consumer](consumer.rs.txt) ran with defaults, `realtime`, `cuda` and `cuda,realtime` against the extracted packages. Both CPU dependency trees excluded CUDA. Registry verification remains pending publication.

## Prepared CUDA latency

After each campaign, each mode completed three runs of 4,096 steps. The table summarizes the confirmation. The [earlier trials](initial/latency.csv) are also available. Times are in µs. The [measurements](latency.csv) separate submission from completion. The illustrative 1 ms threshold gives no deadline guarantee.

| Readback | Median of p50 | Largest p99 | Maximum | Late | Busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 89.49 | 110.41 | 327.47 | 0 | 0 |
| `selected` | 17.09 | 26.42 | 92.39 | 0 | 0 |
| `selected_shared` | 192.07 | 225.22 | 3193.48 | 1 | 0 |

## Replay

From the repository root, run `python3 benches/report.py docs/measurements/e53811f --output target/replay-e53811f` and compare with the [saved report](report/README.md). Append `/initial` to the input path and choose another output directory to reproduce the first campaign. See the [verification and benchmarking procedure](../../../benches/README.md) for a new run. The [qualification record](qualification.json) identifies the source and checks.
