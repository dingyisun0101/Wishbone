# CPU and CUDA workload comparison

[Summary and memory](workloads.csv) · [First pass configurations](results.csv) · [First pass samples](samples.jsonl.gz) · [Release criteria](../../../contracts/release.md)

The December 30, 2026 comparison at `93a9c52` ran eight cases across the seven workload families. The first pass used the standard twelve-worker ceiling. Four of eight automatic medians were within 10% of the fastest fixed configuration in that pass. After the [worker and library comparisons](#worker-limits-and-library-comparisons), **three of eight** remained within 10%. The release criteria apply independently to each workload and remain open.

## Recurring work

Each entry is a median in microseconds per complete step over 21 samples. The automatic run collected summary statistics. The CPU and GPU columns pin placement with statistics disabled. The comparison column names the fastest measured profile with collection disabled in this pass. The ratio divides automatic time by that profile's time.

| Case | Automatic | CPU | GPU | Comparison | Ratio |
| --- | ---: | ---: | ---: | --- | ---: |
| Dense product | 274.97 | 268.14 | 341.52 | Wishbone CPU, 268.14 | 1.025 |
| Strided product | 300.51 | 451.55 | 339.93 | faer, 270.51 | 1.111 |
| Sparse product | 23.25 | 22.87 | 112.61 | Rust stencil, 14.34 | 1.621 |
| Particle step | 183.44 | 181.01 | 978.56 | Wishbone CPU, 181.01 | 1.013 |
| Field update | 54.37 | 53.74 | 232.16 | ndarray, 24.94 | 2.180 |
| Graph query | 0.993 | 0.695 | — | Wishbone CPU, 0.695 | 1.427 |
| Contraction | 28.20 | 28.14 | 56.36 | Wishbone CPU, 28.14 | 1.002 |
| Checkpoint | 1,734.26 | 1,750.41 | — | Wishbone CPU, 1,750.41 | 0.991 |

All automatic timed loops in this pass stayed on the CPU. Repeated inputs can favor the GPU in other workloads, including [families of matrices](../../47a33c5/README.md) and [matrix–vector pairs](../../60e3755/README.md). Graph queries and checkpointing are host workloads. Checkpointing has no independent equivalent in this harness.

### Where time went

- The field step computes a neighbor sum, scales the result and assigns the interior. The CPU summary run measured 20.60, 13.82 and 17.73 µs for those operations respectively. The ndarray loop combines the arithmetic and swaps two buffers. It processes the same 131,075 values and holds the endpoints at zero.
- The sparse input has 65,537 rows and 131,074 stored entries. Wishbone ran faster than general Rust CSR at 42.80 µs and the cuSPARSE reference with pinned readback at 111.04 µs. A direct loop given the stencil pattern in advance remained faster than Wishbone.
- The graph workload queries incidences in a graph with 49,152 vertices. Recording summary statistics increased the fixed CPU median from 0.695 to 1.010 µs. This small absolute change dominates the percentage for a short query.
- For 262,147 particles, combining arithmetic with a known index reversal took 221.26 µs in the direct Rust reference. Wishbone handled the correspondence by identity. For the 65,539 × 3 × 4 contraction the direct faer reference took 49.21 µs.
- For a 262,147-entry checkpoint the CPU summary run spent about 839 µs each in serialization and reconstruction from verified parts. The case does no file I/O.

### What these ratios establish

The [summary](workloads.csv) includes CPU and GPU ratios with summary collection enabled versus disabled. CPU ratios exceeded the 1.02 criterion for sparse products, particles and graph queries. Run-to-run variation matters. For example, the strided CPU median with collection enabled was 310.93 µs, well below the separate disabled run. Those independent measurements cannot establish a speedup from collecting statistics. Each row also gives minimum and maximum automatic times, throughput, peak tracked numerical payload, and the number of steps to recover a positive difference in median preparation plus first-call time. Zero means no extra time to recover. The estimate excludes process startup.

A processor choice still allows internal scheduling decisions. The separate 1.05 dispatch criterion requires matching kernels, layout and a fixed plan. This comparison does not isolate that cost. The 1.10 overall ratios are a performance screen. The run leaves release qualification open.

## Worker limits and library comparisons

[Fastest measured alternatives](combined.csv) · [Matrix worker counts](workers.csv) · [Matrix samples](worker-samples.jsonl.gz) · [CPU limits](cpu.csv) · [CPU samples](cpu-samples.jsonl.gz)

With the additional fixed configurations, **three of eight** automatic cases were within 10% of the fastest comparison. The automatic times below use the original twelve-worker ceiling. The reference uses the fastest median measured within that budget with statistics disabled. The worker column is a limit. A single query may use fewer workers.

| Case | Automatic µs | Fastest comparison | Workers | Comparison µs | Ratio |
| --- | ---: | --- | ---: | ---: | ---: |
| Dense product | 274.97 | OpenBLAS | 8 | 232.63 | 1.182 |
| Strided product | 300.51 | faer | 10 | 266.54 | 1.127 |
| Sparse product | 23.25 | Rust stencil | 12 | 14.34 | 1.621 |
| Particle step | 183.44 | Wishbone CPU | 8 | 175.14 | 1.047 |
| Field update | 54.37 | ndarray | 1 | 24.94 | 2.180 |
| Graph query | 0.993 | Wishbone CPU | 12 | 0.695 | 1.427 |
| Contraction | 28.20 | Wishbone CPU | 12 | 28.14 | 1.002 |
| Checkpoint | 1,734.26 | Wishbone CPU | 1 | 1,709.92 | 1.014 |

For the 384 × 385 by 385 × 387 dense product, NumPy with OpenBLAS 0.3.34 took 232.63 µs at eight workers and 390.03 µs at twelve. The best direct faer median was 256.90 µs at ten. Wishbone with summary collection took 264.62 µs at twelve with CPU placement fixed. The sensitivity to worker count means that testing only at the maximum would have missed the fastest comparison.

The matrix supplement adds 462 observations. The [OpenBLAS program](../../../../benches/compare_openblas.py) checked the loaded library and thread count in a separate process for each of 1, 4, 6, 8, 10 and 12 workers. It checked the first and last F64 products against an integer reference. OpenBLAS remains a comparison library. The runtime uses private Rayon pools and faer so other libraries in the application can keep their thread settings.

The remaining matrix runs used 4, 6, 8 and 10 workers for fixed CPU with summary collection and direct faer for both products. The CPU supplement adds 693 observations across the eight cases with 1, 4 and 8 workers, collection disabled. It repeats the sparse, field and graph runs with collection enabled at each limit. The two supplements reuse the original twelve-worker values in their tables. A blank cell denotes a configuration omitted from that table.

## Automatic CPU and GPU selection

[Automatic worker limits](automatic.csv) · [Additional automatic samples](automatic-samples.jsonl.gz)

The last 336 samples repeated automatic selection at four and eight CPU workers with the same GPU partition. All 1,113 recurring dense products and 1,113 recurring strided products used the GPU at four workers. The corresponding runs used the CPU at eight and twelve. All other cases used the CPU at all three limits.

| Product | Four workers, CPU fixed | Four workers, automatic | Eight workers, automatic | Twelve workers, automatic |
| --- | ---: | ---: | ---: | ---: |
| Dense | 469.05 µs | 327.27 µs | 289.91 µs | 274.97 µs |
| Strided | 484.94 µs | 335.81 µs | 283.13 µs | 300.51 µs |

These four columns all include summary collection. With four workers, using the GPU cut the dense step by 30% and the strided step by 31% compared with the fixed CPU path. Eight workers gave the best automatic strided time here. The main comparison keeps the original twelve-worker limit for all automatic runs to avoid choosing a different setting for each case.

### When the GPU recovered its initial cost

With the four-worker limit, fixed CPU execution finished the first 54 calls sooner in both cases. The [cumulative times](startup.csv) show when the automatic run first held a lead at a sample boundary.

| Product | First 54 calls, automatic / CPU | First observed lead | All 1,134 calls, automatic / CPU |
| --- | ---: | ---: | ---: |
| Dense | 48.04 / 37.33 ms | 162 calls | 405.98 / 541.46 ms |
| Strided | 58.28 / 36.35 ms | 270 calls | 434.79 / 559.32 ms |

Each sample starts with fresh operands. The totals add the first call and the following 53 calls for each sample in recorded order. This includes any GPU initialization that happened during those calls, even if it happened after the first operation. Process launch, runtime setup, input construction and result checks are outside these totals. The lead persisted through the remaining samples. These counts describe two process pairs on this host. The precise crossover within each sample is unknown.

## Repeating a GPU workload

A [separate check](../complex-repeat.jsonl.gz) at the same revision repeated the [large complex F32 product](../../f4f7533/README.md) with 11 samples of 501 steps per profile. Automatic placement used the GPU for all 5,511 timed products. The median was 130.88 µs per product with summary statistics. Explicit GPU execution took 130.09 µs and direct cuBLAS with resident inputs and pinned readback took 129.26 µs. Fixed CPU execution took 431.95 µs and direct faer took 407.72 µs. This check uses a different dtype from the dense F64 workload above and is excluded from the eight-case comparison.

## Verification

The four archives contain 133 configurations and 2,793 samples. Each configuration has 21 samples. The medians and fastest comparisons were recomputed from the recorded nanoseconds before rounding.

The default test run passed 51 tests. The all-feature workspace run passed 72 and set aside 12 hardware tests. Those 12 passed separately in release mode on one physical GPU, including ten driver probes. The device checks covered partitions of 24 and 50 units. The benchmark passed 164 small comparisons. Formatting, Clippy and documentation checks also passed.

The [mixed calculation](../../../../examples/mixed.rs) rotated vectors on the GPU and scaled them on the CPU. The second pass reused the input and uploaded zero bytes. Each pass still downloaded 786,504 bytes. The example checks the last vector and verifies that the source retained its initial value. Multiple physical GPUs remain untested.

## Reproduction

The [same host](../../1a12319/README.md) used twelve of 32 logical processors, a host memory ceiling of 11.25 GiB and an RTX 4090 partition of 50 out of 128 units. Public GPU trials limited numerical VRAM to 8 GiB. The comparison used one process per configuration, with 53 steps per matrix sample, 101 for sparse and particles, 401 for field updates, 501 for graph queries, 151 for contractions and 31 for checkpoints. The shared runner checked both the first and final result for each sample. Initialization, first call and recurring execution have separate timing boundaries. The initial pass completed in 166.21 seconds and recorded 1,302 samples. The largest reported resident set for a process in the timed command was 370,952 KiB. Tracked numerical payload and operating system memory are different measures.

To verify the printed ratios without hardware, run the [recalculation script](recompute.py) in the report directory. It uses the Python standard library and checks each recorded median before selecting the fastest fixed comparison.

```sh
python3 recompute.py | diff -u combined.csv -
```

To collect new measurements, start at the repository root. Build the comparison executable, then set `COMPARE` to its path as printed by Cargo. Enforce CPU affinity and whole-process memory limits on the parent and its children. Use a new output file.

```sh
cargo bench --locked --features cuda --bench compare --no-run
python3 benches/campaign.py "$COMPARE" target/workloads.jsonl --workers 12 --samples 21
python3 benches/compare_openblas.py dense large 8 53 21
"$COMPARE" --measure dense large faer 8 53 21 disabled
"$COMPARE" --measure strided large cpu 8 53 21 summary
"$COMPARE" --measure dense large automatic 4 53 21 summary
cargo run --release --locked --features cuda --example mixed
```
