# Reductions over selected tensor axes

Five public API workloads reduce real F64 tensors. Four retain the middle axis of a 3 × 131,075 × 4 tensor. The fifth sums axes 5, 3 and 1 of a 3 × 16 × 7 × 521 × 8 tensor. All require a complete result on the host.

- [230 configurations](results.csv) and [2,610 individual samples](samples.jsonl.gz) separate input construction, first use and steady execution.
- [1,080 GPU rounds](reductions.csv) compare 15 axis arrangements, four operations and two versions of the CUDA adapter.
- [49,536 paired rounds](schedules.csv.gz) compare two GPU kernels. Each pair uses the same stream, data, output storage and hardware allocation.

Times in the tables are median microseconds per completed step. A worker count is a ceiling. GPU runs include synchronous readback.

## CPU results

The first check used nine samples of nine steps per case at `0eed7ff` and `097e3a9`. These short runs exposed the cost of converting each input position into a full coordinate and then finding the destination. The optimized path groups consecutive retained and reduced axes, then processes neighboring outputs together. For extrema, ties keep the earlier component, including the sign of zero. A NaN sends the input through the canonical scan to report the earliest failed comparison.

| Workload | CPU 1 before | CPU 1 after | CPU 12 before | CPU 12 after |
| --- | ---: | ---: | ---: | ---: |
| Sum | 223.8 | 223.4 | 88.8 | 69.0 |
| Product | 6,353.0 | 237.2 | 6,334.3 | 99.6 |
| Minimum | 20,014.4 | 223.5 | 19,573.4 | 106.8 |
| Maximum | 19,531.2 | 219.4 | 19,494.1 | 181.3 |
| Five-axis sum | 8,944.9 | 192.2 | 8,979.2 | 69.3 |

The archive also includes 11 samples of 51 steps at six CPU worker limits. The direct Rust reference gained parallel execution and pairwise comparisons at `459da2d`. Compare to that stronger version in the longer runs below.

## GPU schedule choice

A lane can compute a whole output by walking the reduction terms in logical order. The new lane kernel advances the input position using a stride and up to two periodic gaps. More complicated patterns use the full coordinate mapping. A block can also cooperate on the same output using a fixed reduction tree. Both choices check for unordered comparisons and retain the earliest component on ties.

The paired sweep at `5520e8e` covered F32 and F64, sums, products, minima and maxima on 24 and 50 streaming multiprocessors. The input shape was (terms / width) × outputs × width. Both outer axes were reduced. Six measured rounds alternated kernel order after warm-up. Each timed round used seven calls per kernel with an immutable resident input. The result at the end of each timed sequence was checked against an independent integer calculation with exactly representable intermediates.

For each configuration we divided the median time of the selected kernel by the faster median. The first rule chose a tree at 256 terms. Both rules were evaluated on the same pair of new kernels to isolate the cost of choosing a schedule. The first two grids informed tuning. The two remaining grids used separate shapes.

| Grid | Configurations | Earlier rule within 10% | New rule within 10% | Mean new ratio |
| --- | ---: | ---: | ---: | ---: |
| Initial tuning | 3,456 | 2,502 | 3,372 | 1.007 |
| Refinement | 1,760 | 1,295 | 1,695 | 1.009 |
| Additional even sizes | 1,824 | 1,513 | 1,719 | 1.018 |
| Additional odd sizes | 1,216 | 991 | 1,173 | 1.009 |

On the 3,040 additional configurations, 16 choices cost more than 1.5 times the faster median. The largest ratio was 2.13 for an F64 product with 6,339 outputs, 432 terms, width 8 and 50 units. The measurements describe one GPU. The rule can miss on other shapes and hardware. Bitwise mode uses a fixed reference width for the scheduling decision to keep grouping independent of the unit allocation.

In the separate 15-shape comparison from `aa25d3a` to `5520e8e`, the median time ratio across all 60 operation and shape pairs was 0.757. The five-axis sum dropped from 55.8 to 22.7 µs. The larger returned vector in the three-axis sum limited the improvement to 96.2 versus 95.3 µs.

## Sustained execution

At `5520e8e` the longer runs used 11 samples of 501 timed steps each. The ordinary GPU column requires that processor throughout. Automatic placement can keep early operations on the CPU while estimating reuse.

| Workload | Automatic 1 | Automatic 4 | Automatic 12 | CPU 12 | GPU | Rust 12 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Sum | 97.3 | 93.5 | 54.5 | 56.8 | 94.7 | 33.7 |
| Product | 97.2 | 94.0 | 54.9 | 54.0 | 95.8 | 34.6 |
| Minimum | 114.1 | 97.5 | 54.0 | 54.9 | 111.7 | 34.0 |
| Maximum | 114.1 | 95.6 | 55.1 | 55.6 | 111.5 | 33.8 |
| Five-axis sum | 25.4 | 25.8 | 26.1 | 43.7 | 24.3 | 42.7 |

For the five-axis sum with a 12-worker ceiling, 486 of 501 recurring calls used the GPU. Each sample uploaded 11,203,584 bytes once and returned 66,688 bytes per GPU call. The very first timed loop averaged 80.1 µs per step. Shorter sequences still pay for the upload and first device use. The archive includes matched runs of 91 steps at `459da2d` and `5520e8e`. With one worker the five-axis sum fell from 67.5 to 34.2 µs per step in those runs.

For the four three-axis reductions, the direct 12-worker Rust loops were faster than automatic Wishbone. This remains a performance gap. The [release criteria](../../contracts/release.md#sustained-performance) also require separate checks of runtime and collection costs.

## Reproduction

Use the [host and build target](../1a12319/README.md) and [benchmark instructions](../../contracts/backends.md). The December 30, 2026 measurements used up to 12 logical processors, 11.25 GiB RAM, one RTX 4090 partition with at most 50 units and an 8 GiB numerical VRAM ceiling. Driver sweeps used a 512 MiB ceiling. The paired rounds record integer nanoseconds per call. The `use_tree` field records the ordinary rule. Each public API sample verifies a first step, then checks the last result of the timed loop.

```sh
cargo test --locked --release -p wishbone-cuda --lib compare_axis_schedules -- --ignored --nocapture
cargo test --locked --release -p wishbone-cuda --lib measure_axis_reductions -- --ignored --nocapture
cargo bench --locked --features cuda --bench compare -- --measure mixedsum large automatic 12 501 11 summary
cargo bench --locked --features cuda --bench compare -- --measure mixedsum large rust 12 501 11 disabled
```
