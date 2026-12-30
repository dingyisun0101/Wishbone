# Extrema and product reductions

[Wishbone](../../../README.md) · [Benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) · [Results in CSV](results.csv) · [962 samples](samples.jsonl.gz)

On a vector of 1,048,579 real F64 entries, automatic placement kept the minimum and maximum on the CPU when twelve workers were available. With only one or four workers it moved repeated reductions to the GPU. A product benefited from GPU execution even against all twelve CPU workers when reuse was sustained long enough.

## Sustained time

Entries are median microseconds per step across eleven samples of 301 steps at `eee2ffd`. Each sample starts with fresh data, includes one verified first operation outside the timed loop, and reuses the same immutable vector for the remaining steps. Each result is one scalar.

| Operation | Rust 1 | ndarray 1 | CPU 1 | CPU 4 | CPU 12 | GPU | Automatic 1 | Automatic 4 | Automatic 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Minimum | 373.53 | 371.65 | 199.86 | 58.90 | 34.89 | 43.56 | 45.88 | 43.75 | 33.64 |
| Maximum | 374.08 | 373.02 | 199.88 | 59.27 | 32.79 | 42.99 | 43.06 | 43.48 | 33.91 |
| Product | 794.49 | 114.04 | 111.97 | 37.44 | 25.78 | 21.52 | 24.08 | 24.41 | 29.98 |

The automatic product used the GPU for the last 127 of 301 timed steps with twelve workers. The 8,388,632-byte upload cost more than the remaining calls saved. The first loop in that process, including device kernel preparation, averaged 96.02 µs per step. The 29.98 µs median exceeds the [overall timing target](../../contracts/release.md) for that interval.

Repeating with 2,049 steps gave the following results. The automatic product used the GPU for 1,875 measured calls, with a single input transfer. The first loop averaged 30.80 µs per step. Runtime initialization, input generation and result verification are separate from these timings.

| Operation | CPU 12 | GPU | Automatic 12 | Automatic range |
| --- | ---: | ---: | ---: | ---: |
| Minimum | 33.93 | 40.46 | 33.11 | 31.85–33.84 |
| Maximum | 33.63 | 40.12 | 33.74 | 33.00–35.72 |
| Product | 26.45 | 20.96 | 20.94 | 20.75–30.80 |

## Matched before and after

The original GPU implementation walked each full reduction on one thread. Each column below uses five samples of three recurring steps, in microseconds per step. These short comparisons use identical shapes and arguments at revisions `97a965d` and `eee2ffd`. The longer runs above measure recurring throughput.

| Operation | CPU 1 before | CPU 1 after | GPU before | GPU after |
| --- | ---: | ---: | ---: | ---: |
| Minimum | 12,043.52 | 201.24 | 128,344.45 | 43.71 |
| Maximum | 12,086.80 | 203.82 | 134,168.82 | 44.02 |
| Product | 2,584.68 | 108.82 | 60,676.87 | 21.53 |

## Correctness and reproduction

The extrema fixture contains repeated equal terms. The product fixture uses signed units and a reciprocal pair of powers of two. The harness checks the result bits against independent references. Driver tests also check the first occurrence of signed zero, infinities, comparison failures at NaNs, unchanged destinations on error, complex products, uneven tiles and a device budget allowing only an eight-byte status word. Checks ran on partitions of 24 and 50 streaming multiprocessors. CPU tests compare strided and dense inputs with multiple worker counts and a memory limit that prevents storing partial results. Floating-point product grouping can change rounding. The bitwise setting fixes the grouping for each supported execution environment.

The machine, process limits and default compiler target match the [earlier reduction study](../1a12319/README.md). Measurements ran on December 30, 2026 using the 50-unit partition, an 8 GiB numerical VRAM ceiling, at most twelve logical CPUs and at most 11.25 GiB of host RAM. Explicit GPU runs used one host worker. Each record stores the exact revision and benchmark arguments. The two intermediate revisions, `da3e0c9` and `3cfee01`, isolate the device and host kernel changes.

```sh
cargo bench --locked --features cuda --bench compare -- --measure min large gpu 1 301 11 summary
cargo bench --locked --features cuda --bench compare -- --measure product large automatic 12 2049 11 summary
cargo bench --locked --features cuda --bench compare -- --measure max large ndarray 1 301 11 disabled
```
