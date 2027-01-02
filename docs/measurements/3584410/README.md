# Wishbone 0.0.6 and Wishbone Physics 0.0.5 release candidate

**Publication withheld.** The [initial campaign](initial/README.md) passed 17 of the 21 sustained comparisons. The [confirmation](report/README.md) passed 16. Both campaigns had inconclusive results. Neither had a statistically confirmed failure. The [release criteria](../../contracts/release.md#sustained-performance) require every workload to pass together.

## What remains unresolved

Each entry below is the ratio of automatic Wishbone time to the fastest eligible independent time, followed by the 95% resampling interval. A workload passes if the unrounded upper endpoint is at most 1.10. Fifteen workloads passed twice. These six were inconclusive at least once.

| Workload | Initial | Confirmation |
| --- | ---: | ---: |
| Field update (`field`) | 0.808 [0.714, 1.247] | 1.180 [0.741, 1.218] |
| Dot product (`dot`) | 0.912 [0.837, 1.466] | 0.930 [0.874, 2.142] |
| Batched matrix-vector product, F64 (`batchmvf64`) | 1.051 [1.009, 1.125] | 1.099 [1.040, 1.225] |
| Sparse update (`sparse`) | 0.703 [0.589, 1.225] | 0.597 [0.558, 0.840] |
| Batched matrix product, F64 (`batchf64`) | 1.025 [0.976, 1.047] | 0.973 [0.892, 1.130] |
| Dense matrix product, F32 (`densef32`) | 1.013 [0.960, 1.045] | 1.067 [1.020, 1.341] |

Field update took 12.11 µs per step against 14.99 µs for the 12-worker Rust reference in the first campaign. In the confirmation it took 18.18 µs against 15.41 µs. The four automatic block medians in the confirmation were 10.99, 18.61, 18.13 and 10.69 µs. Dot product reached 52.59 µs in the second block compared with 16.67 to 20.40 µs in the other three. Batched matrix-vector multiplication was consistently close to the limit, with a confirmation ratio of 1.099 against pinned cuBLAS. These observations warrant separate checks of CPU scheduling and GPU submission and transfer costs on a quiet host.

Both runs used [`3584410`](https://github.com/dingyisun0101/Wishbone/commit/35844102d1b7997d61ee729b7169e14465ab0e95), the same [plan](plan.json), identical profile schedules and matching hashes for the benchmark and catalog binaries. Each included four complete blocks, 2,940 timed processes and 172 diagnostics. The [initial](initial/environment.json) and [confirmation](environment.json) environments used 12 logical CPUs on an Intel Core i9-13900KF, 11,915 MiB of memory and a 70% streaming multiprocessor limit on one RTX 4090. A [preflight check](preflight.csv) before confirmation waited for a 30-second average of at most four busy logical CPUs and 15% GPU use. It cannot establish quiet conditions throughout the campaign. No slow blocks were removed or replaced.

## Correctness and packaging

The [four host configurations](https://github.com/dingyisun0101/Wishbone/actions/runs/53263054118) passed. The [hardware verification](verification.json) includes 119 default tests, 37 real-time checks, two real-time documentation tests, four physics tests, 148 tests with devices hidden, 12 hardware integration tests, 10 backend probes and 15 guide examples. These counts overlap. All 174 workload checks passed. Both campaigns checked and timed 911 executable entries in 477 scenarios and verified 1,647 declarations. See the [catalog](report/catalog.csv) and [six physics scenarios](physics.csv).

The [three local archives](archives.json) contain MITNA-1.1.471, third-party notices and the exact dependency versions. The workspace dry run produced identical archives. All 63 linked package paths resolved. An [independent application](consumer.rs.txt) ran against extracted archives with defaults, `realtime`, `cuda` and `cuda,realtime`. Both CPU dependency trees excluded CUDA. The registry consumer check remains pending publication.

## Prepared CUDA latency

The [latency record](latency.csv) contains three runs of `cargo bench --offline --locked --features realtime,cuda --bench realtime_cuda` on 65,536 real F64 components. Each row covers 12,288 completed steps. Durations in microseconds include input, submission, polling and readback. The median is the median of the three trial medians. The p99 column gives the highest trial p99.

| Readback | Median | Highest p99 | Maximum | Over 1 ms | Busy |
| --- | ---: | ---: | ---: | ---: | ---: |
| `full` | 88.86 | 201.35 | 345.72 | 0 | 0 |
| `selected` | 17.62 | 45.20 | 216.49 | 0 | 0 |
| `selected_shared` | 192.74 | 473.84 | 3256.27 | 23 | 0 |

The selected-component case with competing GPU work exceeded the illustrative 1 ms budget 23 times. The measurements provide no hard deadline guarantee.

## Reproduction

Use the [locked procedure](../../../benches/README.md) at the recorded revision to take fresh measurements. To replay both archived reports at the revision containing this record, use fresh output paths from the repository root.

```sh
set -eu
record=docs/measurements/3584410
python3 benches/report.py "$record/initial" --output target/replay-3584410-initial
diff -ru "$record/initial/report" target/replay-3584410-initial
python3 benches/report.py "$record" --output target/replay-3584410-confirmation
diff -ru "$record/report" target/replay-3584410-confirmation
```

For the downstream check, build the three archives at `3584410` with `cargo package --workspace --locked --offline --no-verify`. Extract each archive under an `extracted` directory. In a sibling application directory place the [manifest](consumer.toml.txt), [lockfile](consumer.lock.txt) and [source](consumer.rs.txt) at `Cargo.toml`, `Cargo.lock` and `src/main.rs`. Run `cargo run --locked` once with defaults and then with each of the three feature selections above using `--features`.
