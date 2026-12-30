# Device reuse and reproducible reductions

[Wishbone](../../../README.md) · [Workloads](../../contracts/backends.md#running-the-comparison-harness) · [Results in CSV](results.csv) · [623 samples](samples.jsonl.gz)

With the same 1,048,579 pairs of F64 inputs on the same GPU, the median time for a bitwise dot product fell from **37,545 µs to 26.2 µs**. The earlier kernel accumulated every term in one thread. The new kernel assigns terms to fixed groups of lanes and combines their partial sums in a fixed tree. The ordinary cuBLAS path took 24.5 µs through Wishbone and 24.1 µs through the direct adapter.

## Recurring work

All entries are median microseconds per completed step. Each process performed eleven runs of 101 timed steps, each after a separate first call with fresh inputs. The table separates the effect of retaining unchanged device data from the change in summation order.

| GPU calculation | Initial `811d8d6` | Reuse `f43d6b9` | Fixed tree `1db29fe` |
| --- | ---: | ---: | ---: |
| Dot, ordinary | 23.0 | 23.2 | 24.5 |
| Dot, bitwise | 37,382.9 | 37,544.7 | 26.2 |
| Particles, ordinary | 3,988.2 | 1,819.2 | 1,757.6 |
| Particles, bitwise | 10,201.0 | 7,944.8 | 1,755.4 |

For the updated bitwise kernel, the dot samples ranged from 26.0 to 26.5 µs and the particle samples from 1,745 to 1,781 µs. The harness checks each first and last result against exact values. Separate hardware checks exercised both conjugation conventions, partial blocks, a constrained workspace and cancellation in F32. The cancellation check returned the same bits across repeated calls and two partitions of 50 and 24 streaming multiprocessors. A fixed parallel grouping can produce a different rounded answer from a sequential sum.

### Particle updates

Each step scales 262,147 three-component velocities, aligns the displacement with the opposite particle order, updates positions and calculates three component sums. The device now keeps the correspondence and reuses values on either side of an operation. The median host upload fell from 18,874,592 to 8 bytes per step. The first timed sample also uploaded the 6,291,528-byte velocity array once after workspace growth. Every step still returned 12,583,080 bytes to the host. With twelve CPU workers, the same calculation took 163 µs at `f43d6b9`. This host-visible workload still favors CPU execution.

Ordinary field evolution took 691 µs before the workspace change and 695 µs after it. The two neighboring views change on every step. Their inputs cannot stay resident across host writes. The same runs measured 604 and 599 µs for ordinary addition. The raw files contain the CPU and automatic controls as well.

## Memory bandwidth

The separate `stream` case at `811d8d6` adds two vectors of 104,857,603 F32 components in place. Each process ran five samples of thirteen timed steps, after one verified first step. The total input size exceeds 800 MiB by 24 bytes.

| Configuration | Median milliseconds per step |
| --- | ---: |
| Wishbone CPU, 1 worker | 34.54 |
| Wishbone CPU, 4 workers | 21.37 |
| Wishbone CPU, 8 workers | 19.98 |
| Wishbone CPU, 12 workers | 20.14 |
| Automatic, 12 workers | 20.03 |
| Required GPU | 160.48 |
| Rust, 1 worker | 33.93 |
| ndarray, 1 worker | 33.95 |

The required GPU case uploaded no numerical input during the recurring loop. Every step allocated and returned a 419,430,412-byte host result. These measurements include allocation and readback. They cannot establish the bandwidth of an isolated device kernel.

## Reproduction

Measurements ran sequentially on December 30, 2026 under Linux x86-64 with Rust 1.100.1, locked dependencies, the optimized benchmark profile and default target settings. The Core i9-13900KF process used logical CPUs `0,2,4,6,8,10,12,14,16,17,18,19`, with a 12-CPU quota, 11.25 GiB memory limit and no swap. The RTX 4090 admitted 50 of 128 streaming multiprocessors with an 8 GiB numerical memory budget. The required GPU profiles used one host worker. All three binaries passed all 26 small reference checks.

The JSON Lines file records the implementation revision and arguments for each configuration. Timing excludes process and runtime startup, input preparation, first use, result checks and statistics queries. Setup and first-call times appear separately. The direct cuBLAS reference uses the same driver adapter, hardware partition, input reuse and host result. It bypasses Wishbone scheduling and statistics. These measurements cover one system and a subset of the [release criteria](../../contracts/release.md).

```sh
cargo bench --locked --features cuda --bench compare -- --measure dot large gpu-ordered 1 101 11 summary
cargo bench --locked --features cuda --bench compare -- --measure particles large gpu 1 101 11 summary
cargo bench --locked --features cuda --bench compare -- --measure add stream cpu 8 13 5 summary
```
