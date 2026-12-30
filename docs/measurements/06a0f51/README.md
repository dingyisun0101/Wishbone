# Complex sums, products and norms

[Benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) · [388 configurations](results.csv) · [3,588 samples](samples.jsonl.gz) · [4,400 GPU comparisons](trees.csv)

## Choosing a backend for a repeated calculation

Each vector has 1,048,579 complex entries. The table shows median microseconds per step across eleven samples of 501 steps. CPU and automatic runs admit twelve workers. The GPU has 50 units. The direct faer reference uses twelve workers for sums and norms. Products use a direct twelve-worker Rust reduction. The last column counts GPU calls inside each automatic timed loop.

| Operation | Component | CPU | Direct CPU | GPU | Automatic | GPU calls |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Sum | F32 | 24.8 | 18.8 | 14.0 | 15.9 | 486 |
| Sum | F64 | 45.1 | 34.2 | 24.9 | 29.3 | 486 |
| Product | F32 | 35.6 | 162.9 | 13.9 | 15.0 | 498 |
| Product | F64 | 56.3 | 162.7 | 48.8 | 56.3 | 261 |
| Norm | F32 | 45.9 | 25.2 | 16.7 | 19.0 | 498 |
| Norm | F64 | 78.1 | 43.4 | 51.7 | 55.5 | 486 |

The direct cuBLAS norm took 18.5 µs for F32 and 156.3 µs for F64 with resident inputs and page-locked readback. Wishbone uses a scaled CUDA norm to handle extreme magnitudes. The direct parallel faer norm was faster for F64 on this machine. The private CPU team also took longer than the direct calling pool. In the worker sweep at `27695e2`, the same F64 norm with a twelve-worker calling pool took 58.4 µs compared with 76.1 µs with a private limit.

The first call in each sample precedes the recurring timer. An explicit GPU request uploads the vector on that first call. With automatic placement, the first upload can occur in the timed loop. Automatic selection delayed moving F64 products until it had observed a long run. The 501-step result for that case tied the CPU. Shorter sequences can lose time to a transfer. For example, with 15 timed steps, the F32 norm took 75.8 µs per step with automatic placement and 50.4 µs with the CPU.

## Library and kernel choices

The CPU uses faer for long complex sums and ndarray for block products. It combines partial results in a fixed order, including when the memory limit prevents retaining the partial array. In nine samples of 15 steps, the twelve-worker F32 product went from 3,796.0 µs at `92639e1` to 53.2 µs at `06a0f51`. F64 went from 3,094.7 to 64.2 µs. Direct single-worker ndarray took 215.7 and 354.6 µs in the second run.

On the GPU, `d980124` introduced a kernel that keeps the last five levels of a scalar reduction in one warp. The binary tree, order of operands and handling of incomplete tiles are unchanged. The direct test alternated the two kernels on resident data and verified bitwise equality of each group's final result. It covered 400 configurations of width, domain, operation, length and GPU units, with eleven paired rounds each. For the 352 configurations where the runtime selects the new path, the median ratios of new to previous time were 0.943 at 50 units and 0.944 at 24. Two configurations at 24 units were up to 0.7% slower. Long F64 sums and inner products retain the general kernel.

## Reproduction

The December 30, 2026 runs used the [same host](../1a12319/README.md) with twelve logical processors, a host memory ceiling of 11.25 GiB and one RTX 4090. Device comparisons used 50 and 24 units successively. The public calls enabled summary statistics. Direct references disabled statistics. Each measured sample checks the first and last answer. Powers of $i$ and one $1+2i$ entry keep all intermediate integer products bounded. Fractional values, striding, tight memory and worker counts are covered separately in `tests/complex_reductions.rs`.

```sh
cargo bench --locked --features cuda --bench compare -- --measure complexproductf64 large automatic 12 501 11 summary
cargo bench --locked --features cuda --bench compare -- --measure complexnormf64 large faer 12 501 11 disabled
cargo test --locked --release -p wishbone-cuda --lib compare_scalar_trees -- --ignored --nocapture
```
