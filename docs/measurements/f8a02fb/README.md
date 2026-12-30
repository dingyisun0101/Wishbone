# Long vector norms and normalization

[Wishbone](../../../README.md) · [Benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) · [Results in CSV](results.csv) · [724 samples](samples.jsonl.gz)

The norm of a reusable million-component F64 vector took **38.9 µs** on the GPU. Normalizing the same vector and returning every component took **827 µs**. With twelve CPU workers these operations took 44.4 µs and 142 µs. A faster norm alone does not predict the faster normalization.

## Sustained measurements

Each cell gives the median microseconds per recurring operation on revision `f8a02fb`. Large vectors had 1,048,579 entries and used 11 samples of 101 steps. Medium vectors had 65,539 entries and used nine samples of 301 steps. Every step used the same immutable input in each sample. The CPU columns use the ordinary numerical policy. The GPU was restricted to 50 streaming multiprocessors. Automatic placement used the CPU for both operations.

| Size and operation | CPU 1 | CPU 4 | CPU 12 | Automatic 12 | GPU | GPU bitwise | Direct faer | Direct cuBLAS |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Large norm | 160.9 | 51.7 | 44.4 | 43.9 | 38.9 | 39.0 | 160.9 | 168.8 |
| Large normalization | 626.9 | 165.2 | 141.9 | 148.8 | 827.4 | 830.3 | 557.5 | — |
| Medium norm | 8.8 | 7.8 | 15.7 | 15.3 | 15.6 | 15.4 | 8.5 | 89.4 |
| Medium normalization | 35.0 | 18.6 | 32.3 | 32.9 | 98.1 | 99.1 | 33.3 | — |

The large norm ranged from 38.8 to 39.1 µs on the GPU, and from 42.9 to 46.6 µs on twelve CPU workers. A repeated GPU norm returned eight bytes. Normalization returned 8,388,632 bytes. Neither operation uploaded numerical input in the measured loop. The direct cuBLAS reference also reused its device input. The faer normalization reference used the library norm followed by division in Rust.

The first large GPU norm in its process took 19.88 ms, compared with 0.166 ms for twelve CPU workers. At the measured recurring advantage of 5.44 µs, recovering that first-call difference would take about 3,620 further calls. On a fresh input in an already running process, the median first-call difference was 689 µs, equivalent to about 127 further calls. GPU normalization had no recurring time advantage to recover its startup cost. These estimates exclude runtime initialization and input preparation. The CSV records preparation separately.

## Matched comparison with the original implementation

The initial implementation used successive calls to hypot and one GPU thread per member. Both revisions below ran the same five samples of three steps each. These short runs establish the size of the change. Use the longer runs above for steady throughput.

| Large operation | CPU 12 at `82a1448` (µs) | CPU 12 at `f8a02fb` (µs) | GPU at `82a1448` (µs) | GPU at `f8a02fb` (µs) |
| --- | ---: | ---: | ---: | ---: |
| Norm | 15,130 | 145 | 265,046 | 39.3 |
| Normalization | 15,852 | 225 | 525,296 | 846 |

The raw data also include nine samples of 51 steps on `0d59841`. That intermediate GPU kernel divided by the maximum magnitude in each block. The final kernel finds a power of two from the largest exponent and reduces each group of 32 threads before combining the eight groups. On the CPU, faer evaluates fixed blocks, followed by a deterministic combination of partial lengths. Exceptional results trigger a rescaled calculation.

## Numerical checks and reproduction

The bounded integer inputs have an exact sum of squares in F64. The harness validates the norm or every normalized component after the first and last steps against the [specified tolerance](../../contracts/backends.md#running-the-comparison-harness). Separate driver tests cover exact 3-4-5 triangles at extreme scales, mixed exponents, complex vectors, invalid members, a constrained workspace and reproducibility on partitions of 24 and 50 units. Host tests cover strided inputs, multiple worker counts and failed in-place normalization. Direct cuBLAS nrm2 is a timing reference for bounded inputs. Wishbone uses its scaled kernel to preserve subnormal results and give infinity precedence over NaN.

Runs used Rust 1.100.1, locked dependencies, the optimized benchmark profile, default target settings and Linux x86-64 on December 30, 2026. The Core i9-13900KF process used CPUs `0,2,4,6,8,10,12,14,16,17,18,19`, a twelve-CPU quota, 11.25 GiB memory limit and no swap. The RTX 4090 used 50 of 128 streaming multiprocessors and an 8 GiB numerical memory limit. Each configuration ran separately. Required GPU execution used one host worker. Wishbone recorded summary statistics. The direct references used disabled statistics. Timed loops exclude runtime initialization, first use, checks and statistics queries. This study covers one machine and a subset of the [release criteria](../../contracts/release.md).

```sh
cargo bench --locked --features cuda --bench compare -- --measure norm large gpu 1 101 11 summary
cargo bench --locked --features cuda --bench compare -- --measure norm large cublas-reuse 1 101 11 disabled
cargo bench --locked --features cuda --bench compare -- --measure normalize large cpu 12 101 11 summary
```
