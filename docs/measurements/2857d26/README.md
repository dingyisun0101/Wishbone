# Ordered GPU products and automatic placement

On the 50-unit partition of the RTX 4090, a real F64 product of dimensions 384 × 385 × 387 took **323.59 µs** through Wishbone and **437.83 µs** through direct cuBLAS with the same input reuse and page-locked readback. With 12 CPU workers the fastest measured configuration for this size still used faer directly.

The [configuration summary](results.csv) and [4,073 samples](samples.jsonl.gz) cover 259 runs. The [kernel comparison](ordered.csv) adds 936 rounds of three implementations on the GPU. All tables use median microseconds per completed step, including synchronous readback for GPU results.

## Kernel choice

The direct driver comparison used 52 shapes, two precisions and nine measured rounds per combination. It rotated the execution order among three paths after warm-up. Each one reused immutable device inputs and the same output allocation. An independent integer calculation verified every component after each timed loop.

The ordered kernels accumulate each output in increasing contraction index, with one fused multiply-add per term. One path assigns each thread one output. The other shares 32 × 64 output tiles, advancing through the inner dimension in groups of 32. A partial tile skips out-of-range terms. Separate multiplication and reduction calls keep their original rounding boundary.

| Precision and dimensions | One output per thread | Shared tiles | cuBLAS |
| --- | ---: | ---: | ---: |
| F64, 2 × 2 × 2 | 8.31 | 9.55 | 15.32 |
| F64, 32 × 1,024 × 32 | 58.60 | 413.12 | 40.70 |
| F64, 385 × 386 × 386 | 323.56 | 393.44 | 438.99 |
| F64, 1,024 × 1,024 × 1,024 | 4,701.19 | 4,839.97 | 5,386.10 |
| F32, 64 × 64 × 64 | 10.31 | 12.01 | 17.88 |
| F32, 385 × 386 × 386 | 114.74 | 85.62 | 64.72 |
| F32, 512 × 512 × 512 | 223.98 | 150.53 | 110.94 |
| F32, 1,024 × 1,024 × 1,024 | 1,391.77 | 767.20 | 423.75 |

Ordinary execution retains cuBLAS for large F32 products. For bitwise F32 products, tiling helped once there were enough output entries. Large F64 products showed a different pattern on this GPU, which reports a single-to-double throughput ratio of 64. Wishbone applies the wider F64 rule only on devices reporting a ratio of at least 64. It leaves long inner dimensions to the library in ordinary mode. These rules are estimates and can miss the fastest kernel.

The separate driver conformance test used 50 and 24 units. It checked batches with incomplete tiles and cancellation in the last term. Rounding the last product before adding would give zero. Both schedules returned the expected nonzero fused result in both precisions.

## Complete products

The large workload uses a 384 × 385 left operand and a 385 × 387 right operand. The strided version selects the same logical data from larger storage. The following runs used 15 samples of 61 steps. Both Wishbone profiles collected summaries. Direct cuBLAS ran without observation.

| Workload | GPU at `150f26f` | GPU at `18b7144` | Bitwise GPU before | Bitwise GPU after | Direct cuBLAS after |
| --- | ---: | ---: | ---: | ---: | ---: |
| Dense | 437.88 | 323.59 | 604.70 | 342.69 | 437.83 |
| Strided | 438.28 | 323.66 | 604.64 | 323.78 | 437.73 |

The ordinary and bitwise GPU paths used the same ordered kernel at `18b7144` for this shape. The 19 µs difference between dense runs reflects timing variation. In a separate 17-sample run they took 323.72 and 323.81 µs respectively. Each recurring step downloaded 1,188,864 bytes and uploaded zero.

## Placement by CPU limit

The large runs below used 17 samples of 151 steps. Automatic placement includes the cost of a change of device during the timed loop. All samples start with fresh inputs and one separately timed call. At four through six workers the first call used the CPU. The second call uploaded both operands, and subsequent products reused them.

| CPU limit | Automatic before at `18b7144` | Automatic at `2857d26` | Fixed CPU at `2857d26` | Recurring device |
| ---: | ---: | ---: | ---: | --- |
| 1 | 323.44 | 323.79 | 1,480.20 | GPU |
| 4 | 471.23 | 326.58 | 464.00 | GPU |
| 5 | 391.05 | 325.57 | 393.31 | GPU |
| 6 | 351.44 | 325.45 | 343.33 | GPU |
| 7 | 310.73 | 301.93 | 308.97 | CPU |
| 8 | 270.28 | 275.58 | 271.90 | CPU |
| 12 | 267.11 | 280.44 | 316.63 | CPU |

The fixed GPU took 323.65 µs. Direct faer with 12 workers took 259.16 µs. The strided workload made the same placement choices, with 284.25 µs for automatic at 12 workers against 252.61 µs for direct faer. That ratio of 1.125 exceeds the [overall release limit](../../contracts/release.md). The CPU runs varied across processes.

Startup costs also differed. With one worker, the first automatic product in the process fell from 66.59 to 22.07 ms after the runtime stopped loading cuBLAS for an ordered kernel. At four workers, the first 151-step loop averaged 473.44 µs per step including device preparation. The median loop averaged 326.58 µs. Short runs may finish sooner on the CPU.

For the medium case, 15 samples of 401 steps placed repeated products on the GPU with one CPU worker and on the CPU with four or more among the tested limits. At four workers the dense product took 30.92 µs with automatic placement, 29.86 µs on the CPU and 32.97 µs on the GPU.

## CPU data movement and other comparisons

The [earlier movement tests](../b2373fc/README.md) found large single-worker gaps. A repeat at `150f26f` used 11 samples of 101 steps. The updated precision conversion writes each component directly. Affine selection iterates over the exact source interval. Partial sums preserve term order and specialize short runs of slabs.

| Large workload | Wishbone CPU 1 | Rust 1 | Wishbone CPU 12 |
| --- | ---: | ---: | ---: |
| F64 to F32 | 283.26 | 188.63 | 54.39 |
| Every other column | 201.59 | 193.36 | 79.27 |
| Partial sum | 227.86 | 196.51 | 56.03 |

The archive also includes a complete 61-configuration workload run at `b2373fc`, a worker sweep against faer, and a nine-workload comparison of four worker limits at `150f26f`. For example, the field update at `b2373fc` took 50.19 µs in automatic mode against 25.10 µs for the fused ndarray loop. The sparse pair took 57.71 µs against 43.01 µs for direct Rust compressed rows. The graph query used an index while the direct Rust reference scanned incidences. The checkpoint case has no independent implementation with matching integrity checks. These comparisons leave release qualification open.

## Reproduction

Use the [recorded host and build target](../1a12319/README.md) and the [benchmark procedure](../../contracts/backends.md). The December 30, 2026 runs used at most 12 logical CPUs, 11.25 GiB RAM, 50 streaming multiprocessors on one RTX 4090 and 8 GiB of numerical VRAM. Enforce host limits externally. Use the revision and argument array from each compressed record. The driver test prints times in nanoseconds per complete submission.

```sh
cargo test --locked --release -p wishbone-cuda --lib compare_ordered_products -- --ignored --nocapture
cargo bench --locked --features cuda --bench compare -- --measure dense large automatic 4 151 17 summary
cargo bench --locked --features cuda --bench compare -- --measure strided large gpu-ordered 1 61 15 summary
```
