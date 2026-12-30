# Vector families and GPU transfers

[Wishbone](../../../README.md) · [Benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) · [Summary in CSV](results.csv) · [672 samples](samples.jsonl.gz)

For 262,147 three-component F64 vectors, the fastest Wishbone choices on this host used the CPU. A single worker was competitive with the direct Rust loops. Twelve workers reduced the median time to 143 µs for a shared matrix transform, 64 µs for pairwise dot products and 72 µs for cross products. Each GPU request still returns a complete host result.

## Family products

Each cell gives the median time in microseconds per recurring step across seven samples of 21 steps. The initial shared matrix case used revision `0823075`. The initial pairwise products used `0086c72`. The updated measurements used `8bd77ba`. Each case includes the full output allocation. The native Rust and ndarray columns are single-worker measurements from the updated build.

| Operation | CPU 12 before | CPU 12 after | GPU before | GPU after | CPU 1 after | Rust | ndarray |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Shared 3 × 3 matrix | 1,042 | 143 | 9,330 | 576 | 353 | 333 | 513 |
| Dot per pair | 454 | 64 | 5,067 | 243 | 203 | 209 | 332 |
| Cross per pair | 814 | 72 | 7,015 | 565 | 286 | 291 | 295 |

The original GPU transform repeated the coefficients for each member. It uploaded 25,166,112 bytes per step. The paired products uploaded 12,583,056 bytes. The updated kernels reused both unchanged inputs for every recurring step. The matrix and cross products downloaded 6,291,528 bytes per step, while the dot products downloaded 2,097,176. Changing the input or its logical correspondence can require another transfer.

For the same shared matrix, direct faer took 678 µs with one worker and 787 µs with twelve available. Direct cuBLAS with reused inputs took 1,373 µs. These general matrix products used the vector family as a tall, three-column array. Wishbone used short fixed-size transforms for this shape. A different build of the same CPU loop ran faster when the compiler moved coefficient loads outside the inner loop. The table retains the measured result for the named revision.

## Cost of returning a GPU result

A second experiment compared `7962c7e` and `8bd77ba` with nine samples of 51 recurring steps. The change let the driver write directly into a reserved host allocation after validating its size. The vector becomes readable after a successful transfer. The direct cuBLAS adapter received the same change.

| Large case | Before (µs) | After (µs) | Direct cuBLAS after (µs) |
| --- | ---: | ---: | ---: |
| Shared matrix | 878 | 573 | 1,315 |
| Dot per pair | 346 | 242 | — |
| Cross per pair | 871 | 560 | — |
| Dense matrix product | 568 | 505 | 505 |
| Strided matrix product | 570 | 501 | 501 |
| Single vector dot | 23.1 | 23.1 | 22.8 |
| Tensor contraction | 272 | 242 | — |
| Field step | 705 | 604 | — |
| Particle step | 1,769 | 1,135 | — |
| Vector addition | 597 | 406 | — |

The scalar result requires eight bytes, so skipping its initialization saves little. The particle step returns two vectors and three sums, totaling 12,583,080 bytes. For that workload the median recurring time dropped by 36%. The timing includes transfers and synchronization. It does not measure isolated kernel bandwidth.

## Conditions and checks

All configurations ran sequentially on December 30, 2026, with the optimized benchmark profile, locked dependencies, Rust 1.100.1 and default target settings on Linux x86-64. The Core i9-13900KF process used logical CPUs `0,2,4,6,8,10,12,14,16,17,18,19` under a 12-CPU quota and 11.25 GiB memory cap with swap disabled. The RTX 4090 used 50 of 128 streaming multiprocessors and an 8 GiB numerical memory limit. GPU profiles used one host worker. The cuBLAS reference used the same device partition and reused unchanged inputs.

Wishbone used summary statistics. Direct references ran with statistics disabled. Each configuration ran in its own process. Input preparation and first use were timed separately. The harness checked every result component after the first and final calls of each sample. The CSV gives ranges and the first call in the process separately. For example, the first GPU transform in the updated build took 20.6 ms. Repeated timings exclude runtime setup, result checks and statistics queries. Device and driver startup are outside the recurring measurements. The sample records include the exact revision and arguments. These results cover a subset of the [release checks](../../contracts/release.md) on one machine.

```sh
cargo bench --locked --features cuda --bench compare -- --measure family large cpu 12 21 7 summary
cargo bench --locked --features cuda --bench compare -- --measure memberdot large gpu 1 21 7 summary
cargo bench --locked --features cuda --bench compare -- --measure dense large cublas-reuse 1 51 9 disabled
```
