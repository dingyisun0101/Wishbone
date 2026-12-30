# CPU matrix dispatch and CUDA result reuse

[Wishbone](../../../README.md) · [Benchmark definitions](../../contracts/backends.md#running-the-comparison-harness) · [Results in CSV](results.csv) · [All samples](samples.jsonl.gz) · [Previous results](../9e130c9/results.csv) · [Previous samples](../9e130c9/samples.jsonl.gz)

For the 384 × 385 by 385 × 387 F64 matrix product, one CPU worker took **1,484 µs** through Wishbone and **1,482 µs** through faer. With twelve workers the times were **257 µs** and **250 µs**. Automatic mode selected the GPU with one available CPU worker and faer with twelve. The best placement depends on the worker limit and on which buffers can stay on the GPU.

## Recurring steps

Times are median microseconds per step. CPU and automatic headings give the available worker count. Each required GPU run used one host worker. The direct faer and cuBLAS columns include full output allocation. The cuBLAS reference reuses unchanged device inputs and returns all output to the host. An em dash means there was no matching reference in that profile.

| Workload | CPU 1 | CPU 12 | GPU | Auto 1 | Auto 12 | Rust | ndarray | faer 1 | faer 12 | cuBLAS reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1,483.8 | 257.5 | 596.6 | 595.4 | 272.5 | 34,261.3 | 1,699.1 | 1,482.3 | 250.0 | 599.2 |
| Strided | 1,545.4 | 356.3 | 598.8 | 622.4 | 329.0 | 36,508.1 | 1,737.1 | 1,536.7 | 253.5 | 598.9 |
| Dot | 287.8 | 88.7 | 24.6 | 114.4 | 56.3 | 407.8 | 239.1 | — | — | 24.5 |
| Contract | 159.5 | 57.3 | 285.4 | 159.2 | 57.9 | 142.7 | 611.8 | — | — | — |
| Sparse | 351.0 | 346.3 | 273.3 | 341.9 | 344.0 | 323.3 | — | — | — | — |
| Particles | 791.8 | 185.7 | 4,047.6 | 756.5 | 181.4 | 222.0 | 1,267.0 | — | — | — |
| Field | 165.3 | 94.6 | 687.6 | 88.1 | 52.1 | 63.2 | 29.5 | — | — | — |
| Add | 129.7 | 45.6 | 627.7 | 130.1 | 42.4 | 140.3 | 136.7 | — | — | — |

The Rust and ndarray references are single-threaded. The particle reference knows the permutation in advance and combines the update and sum. The field reference combines addition and scaling in one loop. Wishbone executes independent operations. Field timing varied considerably across processes. A 12-worker CPU field step ranged from 83 to 119 µs across the seven samples. The 12-worker strided result ranged from 263 to 412 µs.

## What changed

The previous revision called the automatic and GPU profiles from inside an additional Rayon pool. A 12-worker automatic dense product took 1,273 µs in that configuration. The new harness invokes the runtime-managed pool from the main thread. The same automatic profile took 273 µs. Both runs used faer for every timed product. The CPU profile also switched from an external pool to the runtime-managed pool. Treat the two revisions as different scheduling configurations.

For required GPU operations, Wishbone can reuse the last dense pointwise output for the next left operand. Host writes, workspace growth and unrelated kernels can invalidate it. The counters below are logical numerical payload bytes. They exclude status transfers, CUDA internal traffic and copies within device memory.

| Workload | Upload per step before | Upload per step after | Download per step | Before, µs | After, µs |
| --- | ---: | ---: | ---: | ---: | ---: |
| Add | 4,194,316 | 0 | 4,194,316 | 923.8 | 627.7 |
| Field | 3,145,760 | 2,097,176 | 2,097,168 | 823.5 | 687.6 |
| Particles | 25,166,120 | 18,874,592 | 12,583,080 | 4,611.8 | 4,047.6 |

The required GPU dot product reused both inputs after its first call. Automatic mode with a single worker paid for the initial upload during the timed loop. Its median includes that cost, with a first-sample outlier of 4,934 µs per step. The required GPU dense product took 95 ms on the first call in its process, 809 µs for the median first call on fresh inputs, and 597 µs per recurring step.

## Reproduction

The comparison ran on December 30, 2026 with Linux x86-64, Rust 1.100.1, the release benchmark profile, the checked-in dependency lock and the default compiler target settings. Revisions were `9e130c9d550690e695d3ee66ec57739ab77fa8e7` and `7cbac9a1809a2b21289f6287092ad5503e5148a4`. The Core i9-13900KF host allowed 12 of 32 logical CPUs, specifically `0,2,4,6,8,10,12,14,16,17,18,19`, 11.25 GiB of system memory and no swap. The RTX 4090 admitted 50 of 128 streaming multiprocessors and an 8 GiB numerical budget.

All 26 small checks passed on both builds. Each revision ran 65 configurations sequentially. Each process collected seven samples with fresh inputs, checked the first result, timed 17 subsequent steps and checked the final result. The compressed JSON Lines files contain all 910 samples, arguments and counters. The CSV files also report setup cost, first use and sample ranges. Initialization, verification and statistics queries are outside the recurring times.

```sh
cargo bench --locked --features cuda --bench compare -- --check
cargo bench --locked --features cuda --bench compare -- --measure dense large cpu 12 17 7 summary
cargo bench --locked --features cuda --bench compare -- --measure dense large faer 12 17 7 disabled
cargo bench --locked --features cuda --bench compare -- --measure add large gpu 1 17 7 summary
```

These measurements cover one host and GPU with deterministic inputs and ordinary arithmetic. The [earlier comparison](../a6aaa33/README.md) used the original ndarray product path. Neither run qualifies other machines, multiple GPUs, bitwise mode or device-only pipelines.
