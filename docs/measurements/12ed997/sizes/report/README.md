# Wishbone benchmark report

Revision `12ed997b7588f216b76bd96ffd3a7232d864c56c`. CPU only, up to 12 CPU workers.
174 correctness checks, 256 timed processes and 0 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,162 entries. 812 of 817 executable entries passed in 462 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,345 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 625 | 621 | 621 |
| Functions | 9 | 9 | 9 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 129 | 128 | 128 |
| Constants | 52 | 52 | 52 |

**Incomplete hardware coverage.** A visible CUDA device is required for `Device.memory`, `Device.ordinal`, `Device.units`, `Execution.Device`, `Execution.device`.

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Timing criteria

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 3 | 1 | 4 |
| Dispatch | 1.05 | 5 | 0 | 3 |
| Collection | 1.02 | 3 | 0 | 5 |

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| field | large | 10.87 | fixed (12) | 10.34 | 1.051 [1.029, 1.264] | unverified | rust (12) | 13.5 | 0.805 [0.788, 1.254] |
| stencil | large | 4.004 | fixed (12) | 3.893 | 1.029 [1.002, 1.218] | unverified | rust (12) | 13.51 | 0.296 [0.293, 0.504] |
| field | rows=524291 | 28.1 | fixed (12) | 27.58 | 1.019 [1.014, 1.028] | passed | rust (12) | 43.36 | 0.648 [0.644, 0.655] |
| stencil | rows=524291 | 11.25 | fixed (12) | 11.31 | 0.994 [0.981, 1.004] | passed | rust (12) | 43.49 | 0.259 [0.255, 0.262] |
| field | rows=1048579 | 66.81 | fixed (12) | 65.93 | 1.013 [0.996, 1.133] | unverified | rust (12) | 71.61 | 0.933 [0.918, 1.048] |
| stencil | rows=1048579 | 23.91 | fixed (12) | 23.68 | 1.010 [1.003, 1.013] | passed | rust (12) | 71.96 | 0.332 [0.327, 0.333] |
| field | rows=2097152 | 211.8 | rust (12) | 105.4 | 2.010 [1.841, 2.030] | failed | rust (12) | 105.4 | 2.010 [1.841, 2.030] |
| stencil | rows=2097152 | 73.98 | fixed (12) | 99.48 | 0.744 [0.476, 1.549] | unverified | rust (12) | 105 | 0.705 [0.454, 0.956] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| field | large | 1.000 [0.926, 1.231] | unverified | 1.042 [1.008, 1.058] | unverified |
| stencil | large | 1.004 [0.989, 1.755] | unverified | 1.022 [0.987, 1.209] | unverified |
| field | rows=524291 | 1.003 [1.000, 1.006] | passed | 1.016 [1.010, 1.023] | unverified |
| stencil | rows=524291 | 1.011 [0.987, 1.025] | passed | 0.987 [0.983, 0.991] | passed |
| field | rows=1048579 | 0.998 [0.984, 1.002] | passed | 1.018 [1.014, 1.024] | unverified |
| stencil | rows=1048579 | 0.994 [0.497, 1.009] | passed | 1.010 [0.991, 1.013] | passed |
| field | rows=2097152 | 0.998 [0.465, 1.003] | passed | 1.004 [1.000, 1.009] | passed |
| stencil | rows=2097152 | 2.092 [1.002, 2.209] | unverified | 0.921 [0.481, 1.025] | unverified |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
