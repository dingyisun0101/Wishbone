# Wishbone benchmark report

Revision `35844102d1b7997d61ee729b7169e14465ab0e95`. CPU and CUDA, up to 12 CPU workers.
174 correctness checks, 2940 timed processes and 172 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,558 entries. 911 of 911 executable entries passed in 477 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,647 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 707 | 707 | 707 |
| Functions | 10 | 10 | 10 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 138 | 138 | 138 |
| Constants | 54 | 54 | 54 |

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Sustained performance

**Timing outcome — unverified.** 16 passed, 0 failed and 5 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 253.11 | faer (12) | 453.24 | 0.5584 [0.4899, 1.0188] | passed |
| strided | 257.04 | faer (12) | 340.79 | 0.7542 [0.5620, 0.9840] | passed |
| sparse | 8.2785 | rust-stencil (12) | 13.863 | 0.5971 [0.5579, 0.8404] | passed |
| particles | 162.31 | rust (1) | 239.11 | 0.6788 [0.3901, 0.7485] | passed |
| field | 18.176 | rust (12) | 15.405 | 1.1798 [0.7408, 1.2181] | unverified |
| graph | 0.29179 | rust (1) | 19.116 | 0.0153 [0.0151, 0.0156] | passed |
| contract | 28.728 | faer (12) | 50.093 | 0.5735 [0.5485, 0.6813] | passed |
| checkpoint | 1694.1 | rust (1) | 1757 | 0.9642 [0.9603, 0.9679] | passed |
| map | 3.5969 | rust (12) | 9.8647 | 0.3646 [0.3166, 0.4257] | passed |
| stencil | 6.9873 | rust (12) | 15.484 | 0.4513 [0.2686, 0.5740] | passed |
| convolution | 6.7914 | rust (12) | 13.587 | 0.4999 [0.2927, 0.5107] | passed |
| sum | 17.016 | ndarray (1) | 129.53 | 0.1314 [0.1189, 0.1375] | passed |
| densef32 | 69.913 | cublas-pinned (1) | 65.512 | 1.0672 [1.0199, 1.3405] | unverified |
| batchf64 | 210 | faer (12) | 215.9 | 0.9727 [0.8916, 1.1304] | unverified |
| batchmvf64 | 36.273 | cublas-pinned (1) | 33.001 | 1.0991 [1.0397, 1.2248] | unverified |
| family | 156.61 | rust (1) | 362.78 | 0.4317 [0.4082, 0.4542] | passed |
| add | 28.237 | ndarray (1) | 152.11 | 0.1856 [0.0915, 0.4070] | passed |
| dot | 19.935 | cublas-pinned (1) | 21.424 | 0.9305 [0.8741, 2.1423] | unverified |
| norm | 31.403 | cublas-reuse (1) | 132.12 | 0.2377 [0.2336, 0.2614] | passed |
| complexf64 | 749.01 | cublas-pinned (1) | 893.66 | 0.8381 [0.7999, 0.8988] | passed |
| transpose | 157.08 | ndarray (1) | 677.17 | 0.2320 [0.1817, 0.2402] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 12 | 33 | 18 |
| Dispatch | 1.05 | 23 | 11 | 29 |
| Collection | 1.02 | 8 | 27 | 28 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 16 | 31 | 16 |
| Dispatch | 1.05 | 23 | 11 | 29 |
| Collection | 1.02 | 16 | 23 | 24 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4905 | faer (12) | 0.07193 | 6.819 [6.782, 7.521] | failed | faer (12) | 0.07193 | 6.819 [6.782, 7.521] |
| strided | small | 0.848 | ndarray (1) | 0.09329 | 9.090 [6.621, 9.252] | failed | ndarray (1) | 0.09329 | 9.090 [6.621, 9.252] |
| sparse | small | 1.08 | rust-stencil (12) | 0.04657 | 23.183 [22.985, 35.433] | failed | rust-stencil (12) | 0.04657 | 23.183 [22.985, 35.433] |
| particles | small | 1 | rust (1) | 0.006933 | 144.259 [141.081, 169.119] | failed | rust (1) | 0.006933 | 144.259 [141.081, 169.119] |
| field | small | 1.058 | rust (1) | 0.006172 | 171.472 [169.859, 264.310] | failed | rust (1) | 0.006172 | 171.472 [169.859, 264.310] |
| graph | small | 0.4669 | rust (1) | 0.01661 | 28.113 [27.881, 35.568] | failed | rust (1) | 0.01661 | 28.113 [27.881, 35.568] |
| contract | small | 0.6198 | rust (1) | 0.02216 | 27.973 [24.927, 32.653] | failed | rust (1) | 0.02216 | 27.973 [24.927, 32.653] |
| checkpoint | small | 4.397 | rust (1) | 2.628 | 1.673 [1.666, 1.685] | failed | rust (1) | 2.628 | 1.673 [1.666, 1.685] |
| map | small | 0.1388 | ndarray (1) | 0.002797 | 49.641 [45.595, 57.094] | failed | ndarray (1) | 0.002797 | 49.641 [45.595, 57.094] |
| stencil | small | 0.3196 | rust (1) | 0.005994 | 53.323 [51.233, 54.771] | failed | rust (1) | 0.005994 | 53.323 [51.233, 54.771] |
| convolution | small | 0.3103 | rust (1) | 0.007743 | 40.078 [35.404, 48.234] | failed | rust (1) | 0.007743 | 40.078 [35.404, 48.234] |
| sum | small | 0.1651 | rust (1) | 0.002539 | 65.008 [54.379, 68.121] | failed | rust (1) | 0.002539 | 65.008 [54.379, 68.121] |
| densef32 | small | 0.4934 | faer (12) | 0.03999 | 12.338 [12.166, 12.468] | failed | faer (12) | 0.03999 | 12.338 [12.166, 12.468] |
| batchf64 | small | 0.6822 | rust (1) | 0.187 | 3.648 [3.512, 5.895] | failed | rust (1) | 0.187 | 3.648 [3.512, 5.895] |
| batchmvf64 | small | 0.5255 | rust (1) | 0.05669 | 9.270 [8.893, 9.497] | failed | rust (1) | 0.05669 | 9.270 [8.893, 9.497] |
| family | small | 0.3734 | rust (1) | 0.02683 | 13.916 [12.401, 14.364] | failed | rust (1) | 0.02683 | 13.916 [12.401, 14.364] |
| add | small | 0.1501 | rust (1) | 0.003021 | 49.678 [43.454, 53.558] | failed | rust (1) | 0.003021 | 49.678 [43.454, 53.558] |
| dot | small | 0.1318 | rust (1) | 0.004379 | 30.105 [28.712, 34.962] | failed | rust (1) | 0.004379 | 30.105 [28.712, 34.962] |
| norm | small | 0.3584 | rust (1) | 0.004037 | 88.774 [88.406, 106.149] | failed | rust (1) | 0.004037 | 88.774 [88.406, 106.149] |
| complexf64 | small | 0.5353 | faer (12) | 0.08062 | 6.640 [6.582, 6.702] | failed | faer (12) | 0.08062 | 6.640 [6.582, 6.702] |
| transpose | small | 0.5099 | transpose (1) | 0.03097 | 16.461 [15.385, 18.593] | failed | transpose (1) | 0.03097 | 16.461 [15.385, 18.593] |
| dense | medium | 62.89 | faer (12) | 21.95 | 2.865 [1.118, 50.949] | failed | faer (12) | 21.95 | 2.865 [1.118, 50.949] |
| strided | medium | 31.81 | gpu (1) | 27.6 | 1.152 [1.094, 3.020] | unverified | faer (12) | 28.38 | 1.121 [0.636, 2.239] |
| sparse | medium | 2.515 | fixed (12) | 2.323 | 1.083 [1.065, 1.747] | unverified | rust-stencil (12) | 5.162 | 0.487 [0.472, 0.779] |
| particles | medium | 19.24 | rust (1) | 12.95 | 1.485 [1.426, 1.571] | failed | rust (1) | 12.95 | 1.485 [1.426, 1.571] |
| field | medium | 4.034 | ndarray (1) | 1.34 | 3.011 [2.995, 3.024] | failed | ndarray (1) | 1.34 | 3.011 [2.995, 3.024] |
| graph | medium | 0.4619 | fixed (12) | 0.1867 | 2.474 [2.308, 2.533] | failed | rust (1) | 1.198 | 0.386 [0.370, 0.390] |
| contract | medium | 8.385 | faer (12) | 6.618 | 1.267 [1.242, 1.330] | failed | faer (12) | 6.618 | 1.267 [1.242, 1.330] |
| checkpoint | medium | 56.73 | rust (1) | 55.29 | 1.026 [1.005, 1.030] | passed | rust (1) | 55.29 | 1.026 [0.892, 1.030] |
| map | medium | 0.9072 | rust (1) | 0.7338 | 1.236 [1.211, 1.290] | failed | rust (1) | 0.7338 | 1.236 [1.211, 1.290] |
| stencil | medium | 1.496 | ndarray (1) | 1.338 | 1.118 [1.115, 1.133] | failed | ndarray (1) | 1.338 | 1.118 [1.115, 1.133] |
| convolution | medium | 1.493 | ndarray (1) | 1.407 | 1.060 [1.058, 1.067] | passed | ndarray (1) | 1.407 | 1.060 [1.058, 1.067] |
| sum | medium | 4.554 | ndarray (1) | 4.294 | 1.061 [1.052, 1.070] | passed | ndarray (1) | 4.294 | 1.061 [1.052, 1.070] |
| densef32 | medium | 19.14 | cublas-pinned (1) | 18.06 | 1.060 [1.006, 1.112] | unverified | cublas-pinned (1) | 18.06 | 1.060 [1.006, 1.112] |
| batchf64 | medium | 40.52 | fixed (12) | 39.51 | 1.026 [0.976, 1.116] | unverified | faer (12) | 164 | 0.247 [0.233, 0.270] |
| batchmvf64 | medium | 30.34 | fixed (12) | 30.19 | 1.005 [0.927, 1.053] | passed | cublas-pinned (1) | 104.3 | 0.291 [0.287, 0.306] |
| family | medium | 20.37 | rust (1) | 16.43 | 1.240 [1.227, 1.306] | failed | rust (1) | 16.43 | 1.240 [1.227, 1.306] |
| add | medium | 4.672 | fixed (12) | 2.152 | 2.171 [1.028, 3.763] | unverified | ndarray (1) | 4.375 | 1.068 [0.534, 1.802] |
| dot | medium | 8.284 | ndarray (1) | 7.861 | 1.054 [1.034, 1.074] | passed | ndarray (1) | 7.861 | 1.054 [1.034, 1.074] |
| norm | medium | 8.673 | ndarray (1) | 6.076 | 1.427 [1.420, 1.523] | failed | ndarray (1) | 6.076 | 1.427 [1.420, 1.523] |
| complexf64 | medium | 154.1 | faer (12) | 51.06 | 3.018 [1.251, 6.079] | failed | faer (12) | 51.06 | 3.018 [1.251, 5.821] |
| transpose | medium | 5.257 | ndarray (1) | 4.732 | 1.111 [1.110, 1.117] | failed | ndarray (1) | 4.732 | 1.111 [1.110, 1.117] |
| dense | large | 261.5 | gpu (1) | 236.1 | 1.107 [1.003, 1.180] | unverified | faer (12) | 453.2 | 0.577 [0.537, 0.924] |
| strided | large | 246.4 | gpu (1) | 236.8 | 1.041 [0.994, 1.065] | passed | faer (12) | 340.8 | 0.723 [0.522, 0.896] |
| sparse | large | 94.91 | rust-stencil (12) | 13.86 | 6.846 [0.987, 11.912] | unverified | rust-stencil (12) | 13.86 | 6.846 [0.987, 7.417] |
| particles | large | 171 | fixed (12) | 166.1 | 1.029 [0.777, 1.174] | unverified | rust (1) | 239.1 | 0.715 [0.491, 0.857] |
| field | large | 18.03 | fixed (12) | 10.85 | 1.661 [1.064, 1.742] | unverified | rust (12) | 15.41 | 1.170 [0.714, 1.584] |
| graph | large | 0.4517 | fixed (12) | 0.184 | 2.455 [2.352, 2.527] | failed | rust (1) | 19.12 | 0.024 [0.023, 0.024] |
| contract | large | 29.89 | fixed (12) | 29.13 | 1.026 [0.945, 1.130] | unverified | faer (12) | 50.09 | 0.597 [0.555, 0.657] |
| checkpoint | large | 1696 | fixed (12) | 1699 | 0.998 [0.993, 1.003] | passed | rust (1) | 1757 | 0.966 [0.961, 0.969] |
| map | large | 3.052 | fixed (12) | 3.48 | 0.877 [0.840, 1.470] | unverified | rust (12) | 9.865 | 0.309 [0.306, 0.523] |
| stencil | large | 6.997 | fixed (12) | 5.605 | 1.248 [0.596, 1.708] | unverified | rust (12) | 15.48 | 0.452 [0.278, 0.596] |
| convolution | large | 4.762 | fixed (12) | 6.877 | 0.693 [0.603, 1.182] | unverified | rust (12) | 13.59 | 0.351 [0.298, 0.524] |
| sum | large | 16.08 | gpu (1) | 15.06 | 1.068 [0.990, 1.097] | passed | ndarray (1) | 129.5 | 0.124 [0.117, 0.127] |
| densef32 | large | 76.38 | cublas-pinned (1) | 65.51 | 1.166 [1.027, 1.555] | unverified | cublas-pinned (1) | 65.51 | 1.166 [1.021, 1.555] |
| batchf64 | large | 211.9 | fixed (12) | 208 | 1.019 [0.958, 1.107] | unverified | faer (12) | 215.9 | 0.982 [0.908, 1.105] |
| batchmvf64 | large | 36.71 | cublas-pinned (1) | 33 | 1.113 [1.006, 1.627] | unverified | cublas-pinned (1) | 33 | 1.113 [0.996, 1.627] |
| family | large | 152.4 | fixed (12) | 154 | 0.989 [0.929, 1.047] | passed | rust (1) | 362.8 | 0.420 [0.400, 0.442] |
| add | large | 13.06 | fixed (12) | 20.08 | 0.650 [0.460, 1.042] | passed | ndarray (1) | 152.1 | 0.086 [0.083, 0.180] |
| dot | large | 20.47 | gpu (1) | 17.61 | 1.162 [0.947, 2.000] | unverified | cublas-pinned (1) | 21.42 | 0.955 [0.860, 1.570] |
| norm | large | 32.1 | gpu (1) | 29.32 | 1.095 [1.007, 1.210] | unverified | cublas-reuse (1) | 132.1 | 0.243 [0.234, 0.272] |
| complexf64 | large | 714.5 | gpu (1) | 712.4 | 1.003 [0.973, 1.042] | passed | cublas-pinned (1) | 893.7 | 0.799 [0.787, 0.875] |
| transpose | large | 152.5 | fixed (12) | 154.3 | 0.988 [0.919, 1.010] | passed | ndarray (1) | 677.2 | 0.225 [0.179, 0.234] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.058 [1.038, 1.092] | unverified | 1.233 [1.215, 1.250] | failed |
| strided | small | 1.030 [0.969, 1.041] | passed | 1.093 [1.086, 1.128] | failed |
| sparse | small | 1.044 [1.040, 1.755] | unverified | 1.150 [0.683, 1.169] | unverified |
| particles | small | 1.083 [1.074, 1.104] | failed | 1.275 [1.249, 1.318] | failed |
| field | small | 1.085 [1.066, 1.091] | failed | 1.470 [1.462, 1.567] | failed |
| graph | small | 1.155 [1.147, 1.173] | failed | 2.325 [2.285, 2.351] | failed |
| contract | small | 1.037 [1.017, 1.051] | unverified | 1.164 [1.154, 1.619] | failed |
| checkpoint | small | 1.013 [1.009, 1.018] | passed | 1.107 [1.100, 1.109] | failed |
| map | small | 1.116 [1.073, 1.128] | failed | 1.081 [1.069, 1.177] | failed |
| stencil | small | 1.111 [1.070, 1.133] | failed | 1.327 [1.290, 1.475] | failed |
| convolution | small | 1.082 [1.040, 1.113] | unverified | 1.318 [1.278, 1.405] | failed |
| sum | small | 1.265 [1.212, 1.314] | failed | 1.744 [1.697, 1.815] | failed |
| densef32 | small | 1.049 [1.017, 1.088] | unverified | 1.231 [1.134, 1.255] | failed |
| batchf64 | small | 1.039 [0.982, 1.068] | unverified | 1.191 [1.154, 2.023] | failed |
| batchmvf64 | small | 1.045 [1.032, 1.053] | unverified | 1.237 [1.221, 1.253] | failed |
| family | small | 1.059 [1.045, 1.394] | unverified | 1.251 [0.913, 1.271] | unverified |
| add | small | 1.236 [1.180, 1.324] | failed | 1.745 [1.708, 1.813] | failed |
| dot | small | 1.472 [1.401, 1.496] | failed | 1.951 [1.915, 2.053] | failed |
| norm | small | 1.057 [1.054, 1.060] | failed | 1.267 [1.265, 1.270] | failed |
| complexf64 | small | 1.031 [1.017, 1.043] | passed | 1.191 [1.172, 1.211] | failed |
| transpose | small | 1.045 [1.028, 1.072] | unverified | 1.205 [1.190, 1.217] | failed |
| dense | medium | 0.567 [0.500, 4.549] | unverified | 0.506 [0.041, 1.025] | unverified |
| strided | medium | 0.722 [0.059, 0.984] | passed | 1.641 [1.033, 3.372] | failed |
| sparse | medium | 1.024 [1.022, 1.031] | passed | 1.089 [1.072, 1.110] | failed |
| particles | medium | 0.886 [0.836, 1.118] | unverified | 1.048 [0.869, 1.079] | unverified |
| field | medium | 1.015 [1.014, 1.019] | passed | 1.101 [1.096, 1.104] | failed |
| graph | medium | 1.186 [1.167, 1.264] | failed | 2.393 [2.242, 2.436] | failed |
| contract | medium | 1.002 [0.900, 1.014] | passed | 1.011 [0.998, 1.013] | passed |
| checkpoint | medium | 1.000 [1.000, 1.001] | passed | 1.009 [1.008, 1.011] | passed |
| map | medium | 1.038 [1.030, 1.304] | unverified | 1.007 [0.801, 1.018] | passed |
| stencil | medium | 1.031 [1.010, 1.042] | passed | 1.038 [1.028, 1.055] | failed |
| convolution | medium | 1.021 [1.010, 1.035] | passed | 1.071 [1.069, 1.080] | failed |
| sum | medium | 1.005 [1.001, 1.037] | passed | 1.020 [0.987, 1.058] | unverified |
| densef32 | medium | 0.299 [0.052, 1.787] | unverified | 1.007 [0.296, 27.704] | unverified |
| batchf64 | medium | 0.986 [0.941, 1.071] | unverified | 1.019 [0.936, 1.063] | unverified |
| batchmvf64 | medium | 0.995 [0.924, 1.077] | unverified | 1.025 [1.013, 1.034] | unverified |
| family | medium | 0.987 [0.981, 1.015] | passed | 1.009 [0.985, 1.034] | unverified |
| add | medium | 0.956 [0.932, 2.528] | unverified | 20.281 [0.966, 21.782] | unverified |
| dot | medium | 1.000 [0.982, 1.012] | passed | 1.005 [0.994, 1.017] | passed |
| norm | medium | 1.000 [0.996, 1.015] | passed | 1.023 [1.007, 1.026] | unverified |
| complexf64 | medium | 2.056 [0.172, 2.260] | unverified | 1.041 [0.142, 1.922] | unverified |
| transpose | medium | 1.007 [1.000, 1.010] | passed | 1.010 [1.006, 1.015] | passed |
| dense | large | 1.295 [0.713, 1.750] | unverified | 0.729 [0.559, 1.560] | unverified |
| strided | large | 0.952 [0.598, 1.622] | unverified | 0.698 [0.283, 1.026] | unverified |
| sparse | large | 1.397 [0.573, 12.067] | unverified | 0.563 [0.083, 0.979] | passed |
| particles | large | 1.088 [0.998, 1.807] | unverified | 0.806 [0.605, 1.087] | unverified |
| field | large | 0.938 [0.808, 1.255] | unverified | 1.217 [0.745, 1.745] | unverified |
| graph | large | 1.164 [1.159, 1.184] | failed | 2.428 [2.340, 2.457] | failed |
| contract | large | 1.060 [0.906, 1.080] | unverified | 1.025 [0.987, 1.096] | unverified |
| checkpoint | large | 0.995 [0.990, 1.006] | passed | 1.002 [0.997, 1.008] | passed |
| map | large | 0.689 [0.666, 0.879] | passed | 1.561 [1.028, 3.213] | failed |
| stencil | large | 1.106 [0.599, 3.008] | unverified | 1.198 [0.231, 1.616] | unverified |
| convolution | large | 1.199 [0.989, 1.746] | unverified | 0.998 [0.703, 1.299] | unverified |
| sum | large | 0.980 [0.910, 1.103] | unverified | 0.994 [0.923, 1.033] | unverified |
| densef32 | large | 1.346 [0.736, 2.801] | unverified | 0.771 [0.274, 1.034] | unverified |
| batchf64 | large | 1.023 [0.953, 1.050] | passed | 1.050 [1.006, 1.123] | unverified |
| batchmvf64 | large | 0.944 [0.817, 1.046] | passed | 1.057 [1.005, 1.101] | unverified |
| family | large | 1.020 [0.972, 1.114] | unverified | 1.006 [0.990, 1.036] | unverified |
| add | large | 0.890 [0.692, 1.216] | unverified | 1.362 [0.899, 1.565] | unverified |
| dot | large | 1.002 [0.977, 1.010] | passed | 1.042 [0.991, 1.128] | unverified |
| norm | large | 1.000 [0.994, 1.008] | passed | 1.008 [0.994, 1.016] | passed |
| complexf64 | large | 0.879 [0.857, 1.027] | passed | 1.250 [1.004, 1.345] | unverified |
| transpose | large | 0.969 [0.954, 1.036] | passed | 1.020 [0.961, 1.040] | unverified |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 7.196 | 7.037 | 8.074 |
| integrators | 9.298 | 9.248 | 9.863 |
| fields | 179.828 | 176.572 | 189.355 |
| stochastic | 56.403 | 55.877 | 62.092 |
| network | 17.884 | 17.095 | 20.535 |
| discrete | 12.086 | 11.800 | 15.716 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
