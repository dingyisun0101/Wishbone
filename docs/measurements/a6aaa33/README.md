# CPU and GPU measurements at a6aaa33

[Wishbone](../../../README.md) · [Benchmark definitions](../../contracts/backends.md#running-the-comparison-harness) · [Results in CSV](results.csv) · [All samples in compressed JSON Lines](samples.jsonl.gz)

For unchanged inputs on this machine, Wishbone's repeated dense product took **596 µs** including readback. The direct cuBLAS adapter took **595 µs** with the same reuse policy. For a changing field, one Wishbone CPU worker took **119 µs** and the GPU took **817 µs**. The field still has the largest gap against its best reference.

## Repeated work

Times are median microseconds per complete step. CPU and Auto columns give the available CPU worker count. GPU uses one host worker and 50 streaming multiprocessors. Rust and ndarray each use one worker. The final column uses direct cuBLAS with unchanged device inputs and a full result download.

| Case | CPU 1 | CPU 12 | GPU | Auto 1 | Auto 12 | Rust | ndarray | cuBLAS reuse |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Dense | 1,728.2 | 718.7 | 596.2 | 598.6 | 567.0 | 34,280.1 | 1,694.6 | 595.0 |
| Strided | 1,751.3 | 522.8 | 598.9 | 598.9 | 526.3 | 37,026.9 | 1,728.3 | 618.9 |
| Dot | 223.8 | 46.6 | 24.7 | 112.8 | 64.1 | 410.6 | 234.1 | 24.2 |
| Contract | 153.7 | 49.2 | 273.1 | 152.5 | 60.1 | 133.7 | 605.0 | — |
| Sparse | 344.0 | 345.6 | 261.3 | 344.0 | 343.6 | 316.7 | — | — |
| Particles | 947.4 | 414.0 | 4,591.4 | 972.0 | 458.9 | 227.3 | 1,355.2 | — |
| Field | 118.6 | 117.1 | 817.0 | 118.3 | 128.5 | 64.2 | 31.1 | — |
| Add | 203.0 | 40.6 | 899.8 | 200.9 | 49.8 | 135.8 | 133.7 | — |

- **Automatic placement.** With one CPU worker, the recurring dense product, strided product and dot product ran on the GPU. With twelve available workers these ran on CPU. Automatic dot paid one upload in its 17 timed calls per sample. Required GPU dot had already paid it during first use. Sparse stayed on CPU in automatic mode, leaving a measurable opportunity.
- **Matching references.** The direct cuBLAS reference uses Wishbone's driver adapter with the public object layer removed. It isolates object and placement overhead. With fresh uploads every step, direct cuBLAS took 834 µs for dense, 954 µs for strided and 1,495 µs for dot. Small warm differences between implementations are sensitive to scheduling and device clocks.
- **Transfers.** Sparse evaluates both orientations. After warmup the same compressed matrix and unchanged vector were already on the device. The operation downloaded 1.05 MB per step. Particles sent 25.17 MB and returned 12.58 MB per step. The direct Rust particle reference fuses loops and knows the index correspondence in advance.
- **CPU comparison.** A single worker came within 2% of ndarray for both matrix cases. The standalone Rust particle loop remained faster than any measured Wishbone placement. The field still performs separate add, scale and assignment operations.

## First use

The first call of each process can include library loading, kernel compilation and device preparation. The median first call across fresh samples reuses the process. Runtime construction, pool setup and reference construction are outside these intervals.

| Required GPU | First call of process | Median first call per sample | Recurring per step |
| --- | ---: | ---: | ---: |
| Dense | 1,384 ms | 0.816 ms | 0.596 ms |
| Dot | 89.6 ms | 1.553 ms | 0.025 ms |
| Sparse | 314.6 ms | 0.869 ms | 0.261 ms |
| Field | 17.3 ms | 0.840 ms | 0.817 ms |

The initial dense call was an outlier. These observations include whatever caches and device clocks were present at launch. They do not establish a universal startup cost.

## Reproduction and limits

Measured on December 30, 2026 at commit `a6aaa335011118c915b35d30f616aaecd0958d46` on Linux x86-64. The host was a Core i9-13900KF with 32 logical CPUs and an RTX 4090. A single process group had access to CPUs `0,2,4,6,8,10,12,14,16,17,18,19` with a 12-CPU quota, 11.25 GiB RAM and no swap. CUDA had an 8 GiB numerical budget and a hardware partition of 50 of 128 streaming multiprocessors. All configurations ran sequentially.

The release build used Rust 1.100.1, the checked-in dependency lock, default compiler target settings and the `cuda` feature. All 26 small reference checks passed. Each of the 61 large configurations ran in a fresh process. Each sample validated the first result, timed 17 further steps and validated the last result. The CSV reports the median, minimum and maximum over seven samples. The raw records include every command's arguments, timings and Wishbone operation counters.

```sh
cargo bench --locked --features cuda --bench compare -- --check
cargo bench --locked --features cuda --bench compare -- --measure dense large gpu 1 17 7 summary
cargo bench --locked --features cuda --bench compare -- --measure dense large cublas-reuse 1 17 7 disabled
```

The public CPU profile supplies a Rayon pool. The automatic and GPU profiles install a runtime worker limit, which can change scheduling overhead. All use ordinary numerical mode and summary collection. Direct references disable observation. This run covers one machine, finite deterministic inputs and synchronous host-visible outputs. It does not qualify bitwise reproducibility, multiple devices, arbitrary dtypes, device-only pipelines or release readiness.
