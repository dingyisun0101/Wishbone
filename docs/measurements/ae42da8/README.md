# Complex vector inner products

The fixture forms $\sum_j \overline{x_j} y_j$ and checks both output components against an independent integer calculation. Wishbone now calls faer for CPU blocks of 4,096 complex pairs. The same blocks apply to strided and reindexed vectors. Automatic placement estimates the cost of reading both vectors, including their imaginary components, and reuses unchanged device inputs. The runtime distinguishes left and right conjugation.

## Recurring cost

Times are median microseconds per step. The automatic and CPU columns allowed twelve workers. The first table uses nine samples of 151 steps for medium vectors and 21 steps for large vectors. It compares `98a49c9` with `ae42da8` using the same workload.

| Entries | Component | Automatic before | Automatic after | CPU after | GPU after |
| ---: | --- | ---: | ---: | ---: | ---: |
| 65,539 | F32 | 435.0 | 8.2 | 8.4 | 12.8 |
| 65,539 | F64 | 522.4 | 16.8 | 19.0 | 18.9 |
| 1,048,579 | F32 | 6,863.7 | 116.3 | 65.5 | 18.2 |
| 1,048,579 | F64 | 8,351.7 | 196.3 | 122.7 | 40.8 |

With explicit GPU placement the first call uploads both operands before the recurring timer starts. Automatic placement starts on the CPU. For the large F32 vectors, only six of the 21 timed steps used the GPU. For F64, 18 did. Both transfers finished too late to pay for themselves in those short samples.

The following measurements used eleven samples of 501 steps. The cuBLAS reference used the same device partition, reused its inputs and returned its scalar to page-locked host memory.

| Entries | Component | CPU | Direct faer, twelve workers | Automatic | GPU | Direct cuBLAS |
| ---: | --- | ---: | ---: | ---: | ---: | ---: |
| 65,539 | F32 | 6.6 | 7.2 | 6.8 | 12.7 | 12.0 |
| 65,539 | F64 | 18.6 | 7.0 | 18.9 | 18.5 | 17.7 |
| 1,048,579 | F32 | 43.9 | 32.2 | 22.8 | 18.2 | 17.3 |
| 1,048,579 | F64 | 109.9 | 85.2 | 44.9 | 37.9 | 37.0 |

Direct faer schedules work in the calling pool. A fixed Wishbone worker limit uses a private pool. For medium F64, the private twelve-worker plan stayed serial and a four-worker automatic plan reached 8.7 µs. The gap is sensitive to worker admission, block sizes and host load.

## First use and scope

In the large 501-step trials the first explicit GPU calls in fresh processes took 82.5 ms for F32 and 83.1 ms for F64. The median first calls across samples took 1.50 ms and 2.98 ms. In automatic mode the first GPU use happened inside the timed loop. The first such loops averaged 180.8 µs and 205.8 µs per step. The recurring medians above describe repeated work after library initialization.

The [192 configurations](results.csv) and [1,888 samples](samples.jsonl.gz) also include a worker sweep at `66b5e93`. Each record identifies the revision, arguments and timings. The December 30, 2026 runs used at most twelve logical processors of an i9-13900KF, 11.25 GiB of host memory and 50 units of an RTX 4090 with an 8 GiB numerical allocation limit. Public timings include summary statistics. Direct references disable statistics. See [host settings](../1a12319/README.md) and the [benchmark instructions](../../contracts/backends.md#running-the-comparison-harness).

```sh
cargo bench --locked --features cuda --bench compare -- --measure complexdotf64 large automatic 12 501 11 summary
cargo bench --locked --features cuda --bench compare -- --measure complexdotf64 large cublas-pinned 1 501 11 disabled
cargo bench --locked --features cuda --bench compare -- --measure complexdotf64 large faer 12 501 11 disabled
```
