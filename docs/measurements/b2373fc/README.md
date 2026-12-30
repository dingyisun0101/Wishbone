# Contractions, conversions and selections

On this host the 12-worker CPU finished all three data movement workloads faster than the GPU. The GPU saved an 8 MiB input transfer per repeated conversion and selection. Returning the result to the host still took a large share of each step.

The [configuration summary](results.csv) covers 154 runs. The [1,794 samples](samples.jsonl.gz) include the full revision and arguments for each run. Tables show median microseconds per recurring step with input preparation and the first call measured separately. Wishbone collected summaries unless indicated. Independent references ran with observation disabled.

## Data movement

Each run here used 11 samples of 31 steps. The baseline is `7ed67d8` and the updated build is `b2373fc`. Each operation produced a new object. The source stayed unchanged between steps.

| Workload | CPU 12 before | CPU 12 after | GPU before | GPU after | GPU upload before and after in bytes | GPU readback in bytes |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Convert 1,048,579 real F64 values to F32 | 1,887.53 | 80.75 | 1,193.07 | 333.40 | 8,388,632 → 0 | 4,194,316 |
| Select columns 1 and 3 of 262,147 rows of four | 357.67 | 100.08 | 1,152.05 | 330.77 | 8,388,712 → 16 | 4,194,352 |
| Sum axes 1 and 3 of a 3 × 131,075 × 4 tensor | 6,488.98 | 53.09 | 208.62 | 144.32 | 0 → 0 | 1,048,600 |

Selection uploads the index description. Partial sums already reused the input and now retain the output in device memory when space permits. The host still receives the complete result. The first conversion in the updated GPU process took 18.16 ms. The median first conversion on fresh inputs took 1.09 ms.

| Workload at `b2373fc` | Wishbone CPU 1 | Direct Rust 1 | ndarray 1 |
| --- | ---: | ---: | ---: |
| Conversion | 693.46 | 191.29 | 191.69 |
| Selection | 677.94 | 195.97 | 434.39 |
| Partial sum | 316.26 | 189.80 | 803.12 |

The direct Rust loops won each single-worker comparison. The conversion inputs include signed zero and a halfway case. Each reference uses a native float cast on these representable inputs. Wishbone also checks range and handles exceptional values. The archive includes a separate 101-step CPU scaling run at `f3ffe5b`.

## Contraction over two axes

A 65,539 × 3 × 4 tensor contracts with a 4 × 3 matrix. Each sample uses 151 steps. The smaller case has 4,099 rows and uses 501 steps. Both use 11 samples. Direct faer packs the right operand during preparation.

| Rows | CPU 12 at `0484b66` | CPU 12 at `67d7706` | CPU 1 at `67d7706` | Rust 1 | faer 1 | faer 12 |
| ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| 65,539 | 52.66 | 27.29 | 138.90 | 140.67 | 134.66 | 50.84 |
| 4,099 | 11.30 | 8.37 | 8.49 | 8.22 | 6.64 | 6.69 |

Specializing the short inner loop and writing each row directly into the result cut recurring cost. At 65,539 rows the fastest measured faer configuration used eight workers and took 35.95 µs. At 4,099 rows faer remained faster. A separate 21-sample run on the larger input measured automatic placement at 28.05 µs, CPU at 26.60 µs and GPU at 55.62 µs. With observation disabled the same fixed CPU workload took 26.23 µs.

## Vector families and normalization

The GPU can reuse page-locked output allocations across calls. The following measurements used 11 samples of 51 steps on the large fixtures. All four GPU profiles reused unchanged input data throughout each recurring loop.

| Workload | GPU at `67d7706` | GPU at `fa3b9fe` | CPU 12 at `fa3b9fe` |
| --- | ---: | ---: | ---: |
| Shared matrix applied to a family | 571.29 | 498.11 | 143.19 |
| Cross products | 566.20 | 486.58 | 77.24 |
| Member inner products | 242.09 | 172.42 | 51.40 |
| Normalization | 826.15 | 752.00 | 155.14 |

## Reproduction

Use the [benchmark procedure](../../contracts/backends.md) on the [recorded host and build target](../1a12319/README.md). The December 30, 2026 runs used at most 12 logical CPUs, 11.25 GiB RAM, 50 streaming multiprocessors on one RTX 4090 and 8 GiB of numerical VRAM. Enforce the host limits externally. The first example measures the GPU and the second uses a 12-worker runtime.

```sh
cargo bench --locked --features cuda --bench compare -- --measure gather large gpu 1 31 11 summary
cargo bench --locked --features cuda --bench compare -- --measure axissum large cpu 12 31 11 summary
```

All timings include synchronous completion. Replaying the argument arrays with their recorded revisions reproduces the workloads. Timing variation and the wider [release criteria](../../contracts/release.md) still apply.
