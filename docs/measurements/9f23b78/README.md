# Sparse operators on the CPU and mixed reductions on the GPU

The [configuration summary](results.csv) reports 170 timed configurations. The [2,456 samples](samples.jsonl.gz) retain preparation, first use, recurring times and measurements from the public API. The [CUDA reduction sweep](reductions.csv) records 1,080 additional timed rounds through the device adapter. All figures below use median microseconds per completed step.

## Sparse operators

One step applies the same 65,537 × 65,537 matrix and its transpose to an unchanged F64 vector. Each row has a diagonal weight of 2 and a weight of −1 at the next periodic position. Each call returns a separate full vector. The checks compare every component against independent evaluation of the two differences.

The original CPU implementation cached compressed rows for each orientation. The new path also verifies the coefficient bits and column displacements across the middle of that table. It records the matching interval. SIMD computes adjacent output rows in parallel with the original term order inside each row. The remaining rows use the compressed calculation. A change to the sparse entries discards both tables and both intervals.

| CPU worker ceiling | Earlier Wishbone | New Wishbone | Direct CSR | Direct stencil | faer |
| --- | ---: | ---: | ---: | ---: | ---: |
| 1 | 301.32 | 23.71 | 220.47 | 21.37 | 190.02 |
| 4 | 92.05 | 23.50 | 82.16 | 13.18 | — |
| 8 | 61.32 | 23.74 | 48.85 | 13.05 | — |
| 12 | 57.07 | 23.73 | 43.63 | 13.33 | 189.69 |

Each fixed CPU configuration used 17 samples of 301 steps. The earlier implementation is `aa25d3a`, the new one `9f23b78`. At the 12-worker ceiling the median first step increased from 0.97 to 1.21 ms. This is where Wishbone builds and verifies both tables. The first recurring loop in the new fixed CPU process averaged 161.23 µs per step. All 16 later samples averaged below 25 µs per step. The archive keeps the slow sample in the results.

The direct Rust stencil uses a stronger assumption than the general compression paths. Its formula and periodic boundary are known in advance. The input remains fixed, so setup can add the two ghost cells once. The CSR reference builds two tables, while faer uses a borrowed transpose of one table. All profiles include repeated allocation of ordinary host results, except where a named pinned reference retains its own buffers.

Automatic execution with 12 workers available took **23.06 µs**. The direct stencil still won at 13.33 µs with that limit. The required GPU path took 113.77 µs with cuSPARSE and 99.49 µs in ordered mode. Direct cuSPARSE took 111.15 µs with retained pinned buffers. Both Wishbone GPU paths returned 1,048,592 bytes per step and repeated no input transfers.

The row sweep used 11 samples per configuration. For the two-coefficient F64 stencil the runtime used a single worker through 65,539 rows among these measurements. It divided larger inputs among workers when available. Actual dispatch also depends on coefficient count, precision, boundary work and the memory budget.

| Rows | Wishbone 1 | Wishbone 12 | Direct stencil 1 | Direct stencil 12 |
| --- | ---: | ---: | ---: | ---: |
| 16,387 | 6.69 | 6.69 | 5.23 | 7.10 |
| 65,539 | 22.90 | 22.90 | 22.33 | 13.59 |
| 98,307 | 38.99 | 36.11 | 36.12 | 16.17 |
| 131,075 | 57.89 | 36.86 | 56.81 | 20.96 |
| 524,291 | 272.21 | 86.20 | 278.62 | 52.95 |

### Why the first loop matters

A [separate allocator comparison](allocators.jsonl.gz) at `9f23b78` repeated six CPU configurations with four process-local allocation settings. Four rounds rotated the order of those settings. Each of the 96 fresh processes checked five samples. For each process we kept the first timed loop separate and took the median of the remaining four. The table shows medians across processes for the 12-worker sparse case. Fault counts cover the entire process including setup and checks.

| Allocation setting | First loop per step, µs | Later loops per step, µs | Minor page faults |
| --- | ---: | ---: | ---: |
| System allocator | 171.63 | 23.39 | 72,856 |
| System allocator with a 16 MiB mapping threshold | 81.91 | 80.79 | 147,148 |
| jemalloc | 29.22 | 23.75 | 2,861 |
| oneTBB allocation proxy | 31.75 | 23.11 | 3,094 |

Changing only the allocator setting substantially affected early timings and page faults. The alternative allocators were close to the ordinary system allocator on later sparse loops. The 16 MiB threshold made several steady workloads slower. No application-wide allocator is imposed by Wishbone.

The host had glibc 2.43, jemalloc 5.3.0 and oneTBB 2022.3.0. Each record includes the benchmark arguments, extra environment settings, full revision and process fault counts from the change in child resource usage. The common environment included `MALLOC_ARENA_MAX=2` and `RAYON_NUM_THREADS=12`. The measurements used the same optimized executable as the main sparse comparison.

## GPU reductions over selected axes

The driver sweep compared `647a6e5` with `aa25d3a` on 15 arrangements of reduced (R) and retained (F) axes, for four operations. Each sample used 11 or 31 consecutive calls after warm-up. Input data stayed resident. Each call returned a full host result in page-locked memory and the final result of each round was checked against an independent scan. The inputs are exactly representable integers or signs, which allow exact checks for this sweep. Separate conformance tests cover rounding, signed zero and unordered components.

| Axes | Sum before → after | Product before → after | Minimum before → after | Maximum before → after |
| --- | ---: | ---: | ---: | ---: |
| 3R × 131,075F × 4R | 149.88 → 96.17 | 149.97 → 96.31 | 156.91 → 128.24 | 156.67 → 128.12 |
| 256R × 512F × 8R | 1,198.00 → 19.75 | 1,198.49 → 24.86 | 1,352.40 → 40.19 | 1,352.86 → 40.14 |
| 257F × 17R × 263F | 93.66 → 53.63 | 93.80 → 53.71 | 99.88 → 78.87 | 99.90 → 78.90 |
| 3R × 16F × 7R × 521F × 8R | 170.06 → 55.79 | 170.82 → 56.17 | 185.02 → 76.52 | 185.21 → 76.53 |

All 60 medians fell. The median ratio of new to old time was 0.448. Precomputed strides avoid repeatedly decoding the same coordinates. Fixed reduction trees divide long sequences of terms among threads. Large host results still take time to return.

For the first shape the public GPU sum went from 149.62 to 96.83 µs in ordinary mode and from 145.13 to 95.84 µs in bitwise mode. Those runs used 15 samples of 71 steps at `2857d26` and `aa25d3a`. The archive also includes the 61-configuration workload run at `2857d26` for context. These comparisons do not establish all [release criteria](../../contracts/release.md#sustained-performance).

## Reproduction

Use the [recorded host](../1a12319/README.md) and [comparison procedure](../../contracts/backends.md). The December 30, 2026 runs used up to 12 logical processors, 11.25 GiB host memory and 50 streaming multiprocessors on a single RTX 4090. The GPU workload runs limited numerical device memory to 8 GiB. The driver sweep used 512 MiB. Public API samples run after a checked first step and include statistics in Wishbone summary mode unless the configuration explicitly selects disabled collection.

```sh
cargo bench --locked --features cuda --bench compare -- --measure sparse large cpu 12 301 17 summary
cargo bench --locked --features cuda --bench compare -- --measure sparse large rust-stencil 12 301 17 disabled
cargo bench --locked --features cuda --bench compare -- --measure axissum large gpu 1 71 15 summary
cargo test --locked --release -p wishbone-cuda --lib measure_axis_reductions -- --ignored --nocapture
```
