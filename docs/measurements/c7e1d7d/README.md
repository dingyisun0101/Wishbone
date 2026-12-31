# Automatic placement under sustained load

[Performance studies](../../../README.md#performance-measurements) · [Benchmark plan](../../contracts/benchmark-plan.md) · [Release criteria](../../contracts/release.md)

**Release readiness remains open.** At `c7e1d7d` the driver passed 173 untimed checks. All 1,086 measured processes validated the first and last results using the driver’s checks. The automatic median was within 10% of the fastest observed control for 3 of 21 small cases, 13 of 21 medium cases and 6 of 21 large cases. Several large workloads exceed the target by a wide margin. Each size has its own result.

## Large cases

Time is in microseconds per completed recurring step. The ratio divides automatic time with summary collection by the fastest median among the tested controls with collection disabled. The × column gives host workers. The range uses the same control in both blocks and shows the smaller and larger block ratios. It measures run variation. No confidence level was predeclared.

| Workload | Automatic | Fastest observed × workers | Control | Ratio | Block range |
| --- | ---: | --- | ---: | ---: | ---: |
| `dense` | 299.04 | `gpu` × 1 | 242.84 | 1.23 | 1.14–1.57 |
| `strided` | 351.67 | `gpu` × 1 | 231.90 | 1.52 | 1.51–1.52 |
| `sparse` | 23.49 | `rust-stencil` × 12 | 13.41 | 1.75 | 1.70–1.79 |
| `particles` | 281.99 | `rust` × 1 | 219.64 | 1.28 | 1.28–1.28 |
| `field` | 53.73 | `rust` × 12 | 14.06 | 3.82 | 3.82–3.86 |
| `graph` | 0.98 | `cpu` × 12 | 0.65 | 1.51 | 1.49–1.54 |
| `contract` | 26.43 | `cpu` × 12 | 26.63 | 0.99 | 0.99–1.00 |
| `checkpoint` | 1729.66 | `cpu` × 12 | 1728.34 | 1.00 | 0.99–1.00 |
| `map` | 12.14 | `rust` × 12 | 9.18 | 1.32 | 1.15–1.33 |
| `stencil` | 18.03 | `rust` × 12 | 14.01 | 1.29 | 1.28–1.29 |
| `convolution` | 18.31 | `rust` × 12 | 13.58 | 1.35 | 1.26–1.36 |
| `sum` | 25.06 | `gpu` × 1 | 14.66 | 1.71 | 1.69–1.85 |
| `densef32` | 66.06 | `cublas-pinned` × 1 | 62.62 | 1.05 | 1.05–1.06 |
| `batchf64` | 231.87 | `faer` × 12 | 192.42 | 1.21 | 1.16–1.26 |
| `batchmvf64` | 43.95 | `cublas-pinned` × 1 | 32.76 | 1.34 | 1.29–1.39 |
| `family` | 140.25 | `cpu` × 12 | 141.66 | 0.99 | 0.99–0.99 |
| `add` | 36.47 | `cpu` × 12 | 35.35 | 1.03 | 1.03–1.04 |
| `dot` | 36.83 | `cublas-pinned` × 1 | 19.17 | 1.92 | 1.81–1.99 |
| `norm` | 36.96 | `gpu` × 1 | 27.26 | 1.36 | 1.32–1.40 |
| `complexf64` | 989.58 | `gpu` × 1 | 702.73 | 1.41 | 1.33–1.49 |
| `transpose` | 149.56 | `cpu` × 12 | 149.25 | 1.00 | 0.99–1.01 |

## Interpretation

- The field update with two borrowed slices, arithmetic and a write-back reserved 1,048,608 numerical bytes per step. The equivalent stencil used the same 131,075 entries and recorded no new numerical reservations per recurring step. Its 18.03 µs median was about one third of the slice update’s 53.73 µs. The parallel Rust loop took about 14 µs. Operator choice matters here. Convolution has a different arithmetic order.
- The fastest sparse control receives the stencil structure. Use the separate CSR, faer and cuSPARSE rows for a comparison without that specialization. Checkpoint has only Wishbone placements. No independent equivalent reference was available for that case.
- `cpu` and `gpu` fix processor placement. The internal plan can still change. Comparing those rows cannot isolate dispatch from the kernel or establish the 1.05 dispatch and 1.02 collection limits. The [per-profile data](profiles.csv) include disabled and summary measurements. The [case comparisons](comparisons.csv) show a separate fastest independent control, first-use differences and recovery steps when recurring work saves time. A blank denotes unavailable evidence. The comparisons exclude unmeasured alternatives such as external OpenBLAS.
- The time for each first validated operation and the preparation of its state are reported separately. `cold_first_us` uses only the first sample of each new process. `process_ns` in the transcript includes process startup, all samples, checks and shutdown. These intervals cannot separately attribute runtime initialization, compilation or individual kernel launches. Transfer and reservation columns use Wishbone counters. They do not measure all driver or library allocations.

## Stability

The [step-count study](stability.csv) used 11 independent samples per configuration, each with a first call and then 1, 8, 64 or 512 recurring steps. The [raw observations](stability.jsonl.gz) cover nine automatic workloads. For each workload the recorded numerical payload peak stayed constant across the four horizons. None recorded a recurring layout change. These specific working sets fit without growing the recorded peak. This does not exercise alternating incompatible layouts, general learning or workspace growth outside the counters. The [stability group](stability-usage.txt) peaked at 142,639,104 bytes.

## Reproduction

The [configuration](env.txt) records an i9-13900KF with 32 logical CPUs, an RTX 4090, the lockfile and executable digests, compiler and driver. The process group ran with a 12-CPU quota and affinity to logical CPUs 0, 2, 4, 6, 8, 10, 12, 14 and 16–19. The 11 GiB host ceiling excluded swap. The [cgroup counters](usage.txt) recorded 326,811,648 bytes peak, no out-of-memory events and no quota throttling. CUDA profiles requested one device, at most 70% of its execution units rounded down to an admissible partition, and an 8 GiB numerical VRAM limit. A separate [hardware test](../../../tests/cuda.rs) on the same host with the same limit admitted 88 of 128 units (68.75%). The driver rounds down. This is a limit on available units. No continuous device-utilization or total VRAM trace was collected.

Build the [driver](../../../benches/compare.rs) and run the [campaign](../../../benches/campaign.py) from `c7e1d7d` with CUDA libraries on the library search path. Use a single externally constrained group for each command. The executable path comes from Cargo. The [analysis](../../../benches/summarize.py) and [stability driver](../../../benches/stability.py) were added at `7efb4fd` and used the same binary.

```sh
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=8
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
cargo bench --locked --offline --features cuda --bench compare --no-run
"$EXE" --check
python3 benches/campaign.py "$EXE" results.jsonl --workers 12 --sizes large medium small --samples 11 --blocks 2
python3 benches/summarize.py results.jsonl results.manifest.json .
python3 benches/stability.py "$EXE" stability.jsonl --workers 12
```

The [schedule](results.manifest.json.gz) was generated before timing. Each block used a new process per configuration. The second reversed the profile order within each workload and size. The control is selected by its pooled median over 22 samples. Ratios use medians of complete workloads. The [transcript](results.jsonl.gz) retains all samples and arguments. The [untimed check list](checks.txt) identifies the small fixtures. Reference inputs and numerical checks are defined by the [harness](../../contracts/backends.md#running-the-comparison-harness).
