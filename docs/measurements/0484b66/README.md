# GPU transfers and narrow products

Repeated contractions of a 65,539 by 3 by 4 real F64 tensor with a 4 by 3 matrix took **56.63 µs** on the GPU after the kernel selection change. The fastest measured direct cuBLAS profile took **207.59 µs**. Automatic placement chose the CPU and took **53.93 µs**. These results describe this shape, host and GPU partition.

[Results by configuration](results.csv) and [825 samples](samples.jsonl.gz) separate input preparation, the first call and recurring work. Each compressed JSON line includes the full revision and benchmark arguments. The [kernel comparison](narrow.csv) is a separate experiment with 2,070 rounds over 230 combinations of shape and precision. Times in the tables below are medians in microseconds per complete step. All steps return the numerical result to the host.

## Transferring into the final output

Reusing a bounded pool of page-locked host allocations shortened the synchronous output transfer. Inputs, calls and returned bytes stayed the same for each pair. The pool can reclaim idle buffers under memory pressure. Live snapshots retain their allocations.

| Large GPU workload | Ordinary output at `44b66d0` | Reusable output | Revision | Bytes returned per step |
| --- | ---: | ---: | --- | ---: |
| Field update | 389.45 | 236.37 | `d418e4a` | 2,097,168 |
| Particle update | 1,135.93 | 986.18 | `d418e4a` | 12,583,080 |
| Scaling | 556.31 | 482.27 | `d418e4a` | 6,291,528 |
| Addition | 398.30 | 327.83 | `d418e4a` | 4,194,316 |
| Dense product | 533.82 | 468.06 | `21b04ac` | 1,188,864 |
| Strided product | 502.24 | 437.95 | `21b04ac` | 1,188,864 |
| Sparse pair | 177.56 | 113.56 | `21b04ac` | 1,048,592 |
| Contraction | 243.05 | 209.14 | `21b04ac` | 524,312 |

Each row uses 11 samples of 151 steps for the first four workloads or 51 steps for the last four. The direct references also need the same transfer strategy to isolate the cost of using Wishbone. At `53042c4`, the following profiles all reused unchanged inputs. The direct references disabled observation. Wishbone collected summary statistics.

| Large product | Direct ordinary output | Direct page-locked output | Wishbone | Wishbone / direct page-locked |
| --- | ---: | ---: | ---: | ---: |
| Dense | 503.24 | 436.85 | 437.76 | 1.002 |
| Strided | 502.89 | 436.94 | 438.31 | 1.003 |
| Sparse pair | 175.72 | 111.33 | 112.88 | 1.014 |
| Contraction | 240.79 | 207.45 | 209.23 | 1.009 |

The direct profiles allocate locked storage during sample setup. Wishbone acquires it on demand. The repeated dense GPU result varied from 468.06 to 437.76 µs across the two runs. These ratios are useful for comparison and do not establish the separate [release criteria](../../contracts/release.md) for disabled observation.

## Choosing a kernel for narrow products

At `07bf8a4` the driver comparison alternated the ordered product and cuBLAS GEMM, adding cuBLAS GEMV for a single column. Both operands stayed resident. Each submission included a synchronous readback into the same page-locked allocation. Every path had an untimed warmup and nine measured rounds. The check after each round compared every entry with an independent integer sum.

The median per-round GEMV to GEMM ratio for a single column was 1.000. A dedicated matrix–vector routine alone did little to change the result. For a tall output with short rows, an ordered sum per output often finished sooner. Longer rows or different precisions can favor cuBLAS. Wishbone uses a conservative shape rule for narrow real products, with no change to explicit GPU placement or the bitwise policy.

At `0484b66` each loop also reused the right operand packed in the requested axis order. The complete GPU contraction uploaded zero bytes per recurring step, down from 96. The 4,099-row case ran for 501 steps per sample and the 65,539-row case for 151. Each configuration used 11 samples.

| Profile | 4,099 rows | 65,539 rows |
| --- | ---: | ---: |
| Rust on one worker | 8.23 | 145.09 |
| ndarray on one worker | 33.52 | 539.74 |
| Wishbone CPU on one worker | 9.24 | 157.33 |
| Wishbone CPU on 12 workers | 11.30 | 52.66 |
| Automatic with 12 workers available | 11.69 | 53.93 |
| Wishbone GPU | 17.19 | 56.63 |
| Wishbone bitwise GPU | 17.16 | 55.65 |
| cuBLAS with full upload | 66.98 | 800.41 |
| cuBLAS with resident inputs | 21.90 | 241.82 |
| cuBLAS with resident inputs and locked output | 17.92 | 207.59 |

For the large contraction the first Wishbone GPU call in the process took 20.96 ms. The median first call across fresh input sets was 635 µs. With both operands resident, the median fell to 56.63 µs. CPU launch overhead still matters for the smaller contraction.

## Reproduction

Use the [benchmark procedure](../../contracts/backends.md) and the [same host and build target](../1a12319/README.md). These measurements ran on December 30, 2026 with a ceiling of 12 logical CPUs, 11.25 GiB of RAM, 50 streaming multiprocessors on one RTX 4090 and 8 GiB of numerical VRAM. The direct CUDA and fixed GPU profiles used one host worker. Enforce the group limits externally.

```sh
cargo test --locked --release -p wishbone-cuda --lib compare_products -- --ignored --nocapture
cargo bench --locked --features cuda --bench compare -- --measure contract large gpu 1 151 11 summary
cargo bench --locked --features cuda --bench compare -- --measure contract large cublas-pinned 1 151 11 disabled
```

The kernel test prints one row per round in nanoseconds per complete submission. The archive leaves the GEMV field empty for more than one output column. Other configurations can be repeated using the revision and argument array in their recorded samples.
