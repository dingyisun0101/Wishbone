# Prepared CUDA latency

[Performance studies](../README.md) · [Reproduce the benchmark](../../../benches/README.md#prepared-cuda-latency) · [All three trials](latency.csv) · [Using the API](../../readme/cuda/realtime.md)

At revision `fe7992fa5bc6b591d2e6889c30e5575e4f96d06d`, reading one probe took about one fifth of the typical full-field step time on this machine. A competing GPU calculation increased the one-probe median from about 18 µs to 193 µs. Every case had some steps above 1 ms. A host with a time budget needs a policy for late results even when a typical step fits easily.

## What was timed

Each of three fresh processes ran a full download, a one-probe download, then the same probe with continuous competing work. Each case advanced a 65,536-component real F64 field 4,096 times using a neighbor average with prescribed boundary values. The competitor repeatedly negated 262,144 real F64 components on the same GPU. Calls used explicit GPU placement, default logging, a single outstanding submission and active polling. The benchmark checked the probe each time and the final boundary response. Caller-side Rust heap checks passed. All 36,864 updates completed with zero busy responses.

The table reports **microseconds**. The median column is the median of the three trial medians. The p99 and p99.9 columns are the highest corresponding per-trial percentiles. The maximum and count over the illustrative 1 ms budget cover all 12,288 attempts per case. Submission is part of the step. Step time runs from the host input write through the host result read.

| Readback | Interval | Median | Highest p99 | Highest p99.9 | Maximum | Above 1 ms |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Full field | step | 88.783 | 262.603 | 1,264.703 | 1,326.748 | 9 |
| Full field | submit | 0.512 | 1.223 | 4.220 | 20.025 | 0 |
| One probe | step | 17.825 | 183.445 | 1,204.372 | 1,268.029 | 10 |
| One probe | submit | 0.518 | 1.228 | 2.938 | 6.571 | 0 |
| One probe with competing work | step | 192.930 | 614.132 | 2,376.801 | 3,359.014 | 22 |
| One probe with competing work | submit | 0.534 | 2.530 | 4.682 | 7.816 | 0 |

Setup took 17.6–59.4 ms per plan, with the full field prepared first each time. The order and compiler cache can affect setup. Each plan reserved 1,048,840 device bytes in Wishbone. The measurement excludes runtime startup, final download on selective finish and teardown. These back-to-back trials do not establish a bound on scheduling jitter or a guaranteed update rate.

## Reproduction environment

- Intel Core i9-13900KF and NVIDIA GeForce RTX 4090, driver 580.196.11, Linux 7.0.0-56-generic, Rust 1.100.1.
- The process group had CPUs 0, 2, 4, 6, 8, 10, 12 and 14, a quota of eight CPUs and 8 GiB of host memory. The runtime requested four CPU workers, 512 MiB host and device budgets and 70% of one GPU. The admitted partition had 88 of 128 streaming multiprocessors.
- Use the [checked-in procedure](../../../benches/README.md#prepared-cuda-latency) three times with the default deadline. The CSV preserves each invocation’s output with a trial number added. It reports aggregate statistics in nanoseconds. The timer uses the host clock.

## Separate API checks

The [catalog scenarios](scenarios.csv) cover all 911 executable entries with 477 checked scenarios. Rustdoc verified 1,645 additional declarations. The [compressed catalog data](catalog.json.gz) contains the declarations, scenario labels and samples. Run `python3 benches/catalog.py --cuda --offline --workers 4` to repeat with cached dependencies. These scenarios include local setup, numerical checks and cleanup. The latency measurements above use a separate benchmark to isolate repeated work.

With both features enabled, 150 workspace tests passed with CUDA hidden. On the RTX 4090, all 12 device integration tests and all 10 release-mode backend probes passed. Run these checks from the repository root on a [configured CUDA host](../../readme/cuda/setup.md).

```sh
CUDA_VISIBLE_DEVICES="" cargo test --locked --workspace --all-features -- --test-threads=1
cargo test --locked --all-features -p wishbone -p wishbone-physics --tests -- --ignored --test-threads=1
cargo test --locked --release -p wishbone-cuda --features realtime --lib -- --ignored --test-threads=1
```
