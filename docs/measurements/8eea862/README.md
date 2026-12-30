# Matrix transpose and conjugate transpose

Wishbone now uses ndarray for dense traversal, the Rust transpose crate for long columns or repeated cache-set collisions, and Rayon to initialize independent ranges of large outputs. GPU kernels can exchange a 32 × 32 tile through shared memory. A conjugate transpose flips the imaginary sign bit without changing NaN payloads.

## Public results

Each step materializes a complete row-major result. The input for a plain transpose is real F64. The adjoint uses complex F32. Both occupy eight bytes per entry. The table shows microseconds per step, taking the median of eleven samples. Automatic execution had twelve CPU workers available and used the CPU in all four cases.

| Input | Operation | Automatic before | Automatic after | Direct Rust, twelve workers | ndarray, one worker | GPU after |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| 129 × 131 | Transpose | 38.0 | 5.3 | 5.4 | 4.7 | 19.1 |
| 129 × 131 | Adjoint | 42.2 | 5.5 | 5.7 | 6.1 | 19.1 |
| 1,025 × 1,027 | Transpose | 491.0 | 155.2 | 209.8 | 621.6 | 640.3 |
| 1,025 × 1,027 | Adjoint | 555.7 | 166.2 | 210.6 | 734.8 | 640.4 |

The shorter dimension alone is a poor guide to cost. For a 1,024 × 1,024 real matrix on one worker, Wishbone needed 724 µs, close to 719 µs for the direct blocked library. Direct ndarray traversal took 2,760 µs. With the same thread count on a 1,025 × 1,027 matrix, the direct blocked library took 868 µs and ndarray took 617 µs in the shape sweep. The runtime follows the shape, element width and worker limit. These thresholds can miss on a different machine or under load.

The [201 configurations](results.csv) and [1,791 samples](samples.jsonl.gz) cover the baseline at `02b4745` and the revised implementation at `8eea862`. Medium samples use 501 steps and large samples use 41. The separate 15-shape CPU sweep uses seven samples of 15 steps each. It includes cases where direct parallel Rust still wins. The timing table distinguishes those runs by their explicit dimensions.

## Device selection within the GPU backend

The [2,200 paired rounds](gpu.csv) at `d2242e8` cover 25 matrix shapes and batch counts, both native component widths, real transpose and complex adjoint, and 50 or 24 units on one RTX 4090. Each round alternated the order of the two implementations with the same resident inputs and included a synchronous readback to page-locked memory. Every group checked the complete last result by bytes. A first trial exposed NaN canonicalization during floating-point negation. The retained runs use the corrected sign-bit operation.

For shapes assigned to the tiled kernel, the median of tiled time divided by direct time was 0.983 at 50 units and 0.965 at 24. Data transfer accounts for much of the end-to-end cost. A tile for each 3 × 4 member could more than double the time of the direct path. Those batches stay on the direct kernel.

[CPU tests](../../../tests/transposes.rs) cover edge tiles, membership boundaries, exact budgets, signaling NaNs, signed zero and the failure coordinate of checked integer conjugation. The [CUDA driver tests](../../../tests/cuda_driver.rs) exercise both schedules and both device limits. A single GPU does not qualify other hardware.

## Reproduction

Use the [benchmark instructions](../../contracts/backends.md#running-the-comparison-harness) and [host settings](../1a12319/README.md). The December 30, 2026 runs used at most twelve logical processors of an i9-13900KF and 11.25 GiB of host memory. Wishbone public timings include summary statistics. Direct references have statistics disabled. The timed loop excludes preparation and the first call for each sample.

```sh
cargo bench --locked --features cuda --bench compare -- --measure adjoint large automatic 12 41 11 summary
cargo bench --locked --features cuda --bench compare -- --measure transpose 1024x1024 transpose 1 15 7 disabled
cargo test --locked --release -p wishbone-cuda --lib compare_transposes -- --ignored --nocapture
```
