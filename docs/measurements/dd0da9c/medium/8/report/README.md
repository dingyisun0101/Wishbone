# Wishbone benchmark report

Revision `dd0da9c2ce60cb9be53a533ad31a18ad758fc535`. CPU and CUDA, up to 8 CPU workers.
174 correctness checks, 104 timed processes and 0 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,182 entries. 821 of 821 executable entries passed in 464 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,361 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 626 | 626 | 626 |
| Functions | 9 | 9 | 9 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 129 | 129 | 129 |
| Constants | 55 | 55 | 55 |

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Timing criteria

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 0 | 0 | 2 |
| Dispatch | 1.05 | 1 | 0 | 1 |
| Collection | 1.02 | 0 | 0 | 2 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 0 | 0 | 2 |
| Dispatch | 1.05 | 1 | 0 | 1 |
| Collection | 1.02 | 0 | 0 | 2 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | medium | 30.41 | fixed (8) | 26.77 | 1.136 [0.898, 1.234] | unverified | faer (8) | 29.22 | 1.041 [0.801, 1.159] |
| complexf64 | medium | 55.93 | fixed (8) | 53.46 | 1.046 [0.942, 1.126] | unverified | faer (8) | 62.95 | 0.888 [0.834, 0.978] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | medium | 1.073 [0.984, 1.202] | unverified | 1.149 [0.862, 1.421] | unverified |
| complexf64 | medium | 0.768 [0.654, 1.006] | passed | 1.190 [0.892, 1.231] | unverified |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
