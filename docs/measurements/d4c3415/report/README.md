# Wishbone benchmark report

Revision `d4c341590abe2e59f4e8a86025a905032853f9db`. CPU and CUDA, up to 12 CPU workers.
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

**Timing outcome — unverified.** 17 passed, 0 failed and 4 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 241.2 | cublas-pinned (1) | 444.9 | 0.5421 [0.4886, 0.5500] | passed |
| strided | 241.9 | cublas-pinned (1) | 440.18 | 0.5495 [0.4917, 0.5511] | passed |
| sparse | 15.397 | rust-stencil (12) | 17.994 | 0.8556 [0.5704, 1.2223] | unverified |
| particles | 287.24 | rust (1) | 236.4 | 1.2151 [0.4886, 1.4799] | unverified |
| field | 23.974 | rust (12) | 15.882 | 1.5095 [0.8686, 2.7075] | unverified |
| graph | 0.28421 | rust (1) | 19.421 | 0.0146 [0.0144, 0.0157] | passed |
| contract | 32.779 | faer (12) | 50.368 | 0.6508 [0.5951, 0.7604] | passed |
| checkpoint | 1702.3 | rust (1) | 1750.3 | 0.9726 [0.9672, 0.9732] | passed |
| map | 4.3532 | rust (12) | 10.51 | 0.4142 [0.3106, 0.4300] | passed |
| stencil | 5.2648 | rust (12) | 16.616 | 0.3168 [0.2967, 0.3246] | passed |
| convolution | 6.0374 | rust (12) | 16.312 | 0.3701 [0.3236, 0.7418] | passed |
| sum | 14.799 | ndarray (1) | 144.23 | 0.1026 [0.0978, 0.1028] | passed |
| densef32 | 67.16 | cublas-pinned (1) | 65.005 | 1.0332 [1.0129, 1.0681] | passed |
| batchf64 | 173.29 | faer (12) | 246 | 0.7044 [0.6221, 0.8340] | passed |
| batchmvf64 | 26.361 | cublas-pinned (1) | 30.228 | 0.8720 [0.8486, 0.8785] | passed |
| family | 163.64 | rust (1) | 360.25 | 0.4543 [0.4283, 0.5573] | passed |
| add | 44.554 | ndarray (1) | 153.6 | 0.2901 [0.1029, 1.1303] | unverified |
| dot | 17.552 | cublas-pinned (1) | 19.859 | 0.8838 [0.8223, 0.8857] | passed |
| norm | 28.242 | cublas-pinned (1) | 122.36 | 0.2308 [0.2256, 0.2433] | passed |
| complexf64 | 702.33 | cublas-pinned (1) | 866.17 | 0.8108 [0.8024, 0.8141] | passed |
| transpose | 197.45 | ndarray (1) | 773.58 | 0.2552 [0.2349, 0.2735] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 17 | 32 | 14 |
| Dispatch | 1.05 | 21 | 10 | 32 |
| Collection | 1.02 | 5 | 25 | 33 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 20 | 32 | 11 |
| Dispatch | 1.05 | 21 | 10 | 32 |
| Collection | 1.02 | 8 | 24 | 31 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.5091 | faer (12) | 0.07201 | 7.070 [7.068, 8.524] | failed | faer (12) | 0.07201 | 7.070 [7.068, 8.524] |
| strided | small | 0.8552 | ndarray (1) | 0.09311 | 9.185 [9.007, 14.703] | failed | ndarray (1) | 0.09311 | 9.185 [9.007, 14.703] |
| sparse | small | 1.071 | rust-stencil (12) | 0.0441 | 24.297 [22.676, 24.432] | failed | rust-stencil (12) | 0.0441 | 24.297 [22.676, 24.432] |
| particles | small | 1.013 | rust (1) | 0.007084 | 142.954 [142.650, 165.924] | failed | rust (1) | 0.007084 | 142.954 [142.650, 165.924] |
| field | small | 1.065 | rust (1) | 0.007076 | 150.523 [137.631, 168.979] | failed | rust (1) | 0.007076 | 150.523 [137.631, 168.979] |
| graph | small | 0.4914 | rust (1) | 0.01668 | 29.467 [28.231, 37.031] | failed | rust (1) | 0.01668 | 29.467 [28.231, 37.031] |
| contract | small | 0.6109 | rust (1) | 0.03201 | 19.084 [18.860, 23.259] | failed | rust (1) | 0.03201 | 19.084 [18.860, 23.259] |
| checkpoint | small | 4.318 | rust (1) | 2.568 | 1.681 [1.626, 1.896] | failed | rust (1) | 2.568 | 1.681 [1.626, 1.896] |
| map | small | 0.1347 | ndarray (1) | 0.002997 | 44.934 [30.073, 45.408] | failed | ndarray (1) | 0.002997 | 44.934 [30.073, 45.408] |
| stencil | small | 0.3174 | rust (1) | 0.007079 | 44.839 [32.889, 45.039] | failed | rust (1) | 0.007079 | 44.839 [32.889, 45.039] |
| convolution | small | 0.3088 | rust (1) | 0.007965 | 38.767 [30.901, 46.097] | failed | rust (1) | 0.007965 | 38.767 [30.901, 46.097] |
| sum | small | 0.1605 | rust (1) | 0.002755 | 58.268 [58.014, 70.123] | failed | rust (1) | 0.002755 | 58.268 [58.014, 70.123] |
| densef32 | small | 0.499 | faer (12) | 0.03993 | 12.496 [12.116, 19.340] | failed | faer (12) | 0.03993 | 12.496 [12.116, 19.340] |
| batchf64 | small | 0.6386 | rust (1) | 0.1362 | 4.687 [2.546, 4.908] | failed | rust (1) | 0.1362 | 4.687 [2.546, 4.908] |
| batchmvf64 | small | 0.5168 | rust (1) | 0.05954 | 8.680 [5.660, 9.291] | failed | rust (1) | 0.05954 | 8.680 [5.660, 9.291] |
| family | small | 0.3887 | rust (1) | 0.02744 | 14.163 [12.337, 15.269] | failed | rust (1) | 0.02744 | 14.163 [12.337, 15.269] |
| add | small | 0.1528 | rust (1) | 0.002793 | 54.715 [51.358, 55.867] | failed | rust (1) | 0.002793 | 54.715 [51.358, 55.867] |
| dot | small | 0.1384 | ndarray (1) | 0.00413 | 33.499 [33.432, 39.705] | failed | ndarray (1) | 0.00413 | 33.499 [33.432, 39.705] |
| norm | small | 0.3656 | ndarray (1) | 0.00388 | 94.235 [92.087, 120.607] | failed | ndarray (1) | 0.00388 | 94.235 [92.087, 120.607] |
| complexf64 | small | 0.5594 | faer (12) | 0.08184 | 6.835 [5.997, 7.298] | failed | faer (12) | 0.08184 | 6.835 [5.997, 7.298] |
| transpose | small | 0.5147 | transpose (1) | 0.03305 | 15.573 [15.426, 17.536] | failed | transpose (1) | 0.03305 | 15.573 [15.426, 17.536] |
| dense | medium | 2137 | gpu (1) | 26.96 | 79.256 [60.723, 95.165] | failed | cublas-pinned (1) | 57.61 | 37.092 [26.984, 83.931] |
| strided | medium | 1648 | gpu (1) | 27.33 | 60.291 [50.853, 88.981] | failed | cublas-pinned (1) | 57.71 | 28.548 [23.481, 44.198] |
| sparse | medium | 3.556 | fixed (12) | 2.364 | 1.504 [0.779, 1.762] | unverified | rust-stencil (12) | 4.189 | 0.849 [0.604, 1.079] |
| particles | medium | 25.94 | rust (1) | 13.61 | 1.906 [1.233, 10.306] | failed | rust (1) | 13.61 | 1.906 [1.233, 10.306] |
| field | medium | 4.048 | ndarray (1) | 1.335 | 3.033 [2.991, 3.042] | failed | ndarray (1) | 1.335 | 3.033 [2.991, 3.042] |
| graph | medium | 0.4412 | fixed (12) | 0.1763 | 2.503 [1.757, 2.567] | failed | rust (1) | 1.209 | 0.365 [0.247, 0.372] |
| contract | medium | 8.296 | faer (12) | 6.635 | 1.250 [1.247, 1.456] | failed | faer (12) | 6.635 | 1.250 [1.247, 1.456] |
| checkpoint | medium | 56.87 | rust (1) | 55.44 | 1.026 [1.022, 1.037] | passed | rust (1) | 55.44 | 1.026 [1.022, 1.037] |
| map | medium | 0.9067 | ndarray (1) | 0.736 | 1.232 [1.054, 1.236] | unverified | ndarray (1) | 0.736 | 1.232 [1.022, 1.236] |
| stencil | medium | 1.5 | ndarray (1) | 1.341 | 1.118 [0.870, 1.138] | unverified | ndarray (1) | 1.341 | 1.118 [0.870, 1.138] |
| convolution | medium | 1.49 | ndarray (1) | 1.378 | 1.081 [1.066, 1.094] | passed | ndarray (1) | 1.378 | 1.081 [1.053, 1.094] |
| sum | medium | 4.736 | ndarray (1) | 4.399 | 1.077 [0.996, 1.090] | passed | ndarray (1) | 4.399 | 1.077 [0.938, 1.090] |
| densef32 | medium | 20.81 | cublas-pinned (1) | 19.69 | 1.057 [1.005, 1.173] | unverified | cublas-pinned (1) | 19.69 | 1.057 [0.955, 1.173] |
| batchf64 | medium | 51.17 | fixed (12) | 45.34 | 1.129 [1.017, 1.254] | unverified | faer (12) | 196.2 | 0.261 [0.234, 0.289] |
| batchmvf64 | medium | 32.64 | fixed (12) | 35.47 | 0.920 [0.833, 1.012] | passed | cublas-pinned (1) | 105.6 | 0.309 [0.274, 0.337] |
| family | medium | 21.73 | rust (1) | 16.34 | 1.330 [1.317, 1.816] | failed | rust (1) | 16.34 | 1.330 [1.317, 1.816] |
| add | medium | 3.701 | fixed (12) | 3.605 | 1.027 [0.829, 1.157] | unverified | ndarray (1) | 4.507 | 0.821 [0.623, 1.157] |
| dot | medium | 8.301 | ndarray (1) | 7.98 | 1.040 [1.023, 1.061] | passed | ndarray (1) | 7.98 | 1.040 [1.023, 1.061] |
| norm | medium | 8.753 | ndarray (1) | 6.054 | 1.446 [1.433, 1.820] | failed | ndarray (1) | 6.054 | 1.446 [1.433, 1.521] |
| complexf64 | medium | 2260 | gpu (1) | 56.23 | 40.185 [35.554, 48.752] | failed | cublas-pinned (1) | 100.6 | 22.457 [19.603, 27.328] |
| transpose | medium | 5.29 | ndarray (1) | 4.77 | 1.109 [1.104, 1.509] | failed | ndarray (1) | 4.77 | 1.109 [1.104, 1.509] |
| dense | large | 230.8 | gpu (1) | 229.9 | 1.004 [1.001, 1.033] | passed | cublas-pinned (1) | 444.9 | 0.519 [0.489, 0.540] |
| strided | large | 230.8 | gpu (1) | 230.3 | 1.002 [1.001, 1.005] | passed | cublas-pinned (1) | 440.2 | 0.524 [0.492, 0.525] |
| sparse | large | 15.58 | fixed (12) | 16.12 | 0.966 [0.798, 1.664] | unverified | rust-stencil (12) | 17.99 | 0.866 [0.575, 1.435] |
| particles | large | 211 | fixed (12) | 129.7 | 1.627 [1.012, 1.983] | unverified | rust (1) | 236.4 | 0.892 [0.488, 1.576] |
| field | large | 13.83 | rust (12) | 15.88 | 0.871 [0.844, 1.336] | unverified | rust (12) | 15.88 | 0.871 [0.807, 1.336] |
| graph | large | 0.4509 | fixed (12) | 0.1764 | 2.556 [2.426, 2.573] | failed | rust (1) | 19.42 | 0.023 [0.023, 0.023] |
| contract | large | 35.22 | fixed (12) | 34.73 | 1.014 [0.984, 1.066] | passed | faer (12) | 50.37 | 0.699 [0.606, 0.829] |
| checkpoint | large | 1694 | fixed (12) | 1692 | 1.001 [0.992, 1.003] | passed | rust (1) | 1750 | 0.968 [0.965, 0.968] |
| map | large | 4.379 | fixed (12) | 3.836 | 1.142 [0.987, 1.362] | unverified | rust (12) | 10.51 | 0.417 [0.385, 0.442] |
| stencil | large | 6.023 | fixed (12) | 8.42 | 0.715 [0.680, 1.128] | unverified | rust (12) | 16.62 | 0.362 [0.313, 0.512] |
| convolution | large | 8.236 | fixed (12) | 6.739 | 1.222 [0.838, 2.279] | unverified | rust (12) | 16.31 | 0.505 [0.302, 1.062] |
| sum | large | 14.83 | gpu (1) | 14.63 | 1.013 [1.011, 1.017] | passed | ndarray (1) | 144.2 | 0.103 [0.098, 0.103] |
| densef32 | large | 67.13 | cublas-pinned (1) | 65 | 1.033 [1.021, 1.066] | passed | cublas-pinned (1) | 65 | 1.033 [1.004, 1.066] |
| batchf64 | large | 177.3 | fixed (12) | 206.5 | 0.859 [0.735, 1.063] | passed | faer (12) | 246 | 0.721 [0.634, 0.841] |
| batchmvf64 | large | 26.37 | gpu (1) | 26.18 | 1.007 [0.992, 1.012] | passed | cublas-pinned (1) | 30.23 | 0.872 [0.850, 0.879] |
| family | large | 164.8 | fixed (12) | 164 | 1.005 [0.953, 1.020] | passed | rust (1) | 360.3 | 0.458 [0.432, 0.489] |
| add | large | 25.4 | fixed (12) | 17.36 | 1.463 [0.990, 4.685] | unverified | ndarray (1) | 153.6 | 0.165 [0.103, 0.799] |
| dot | large | 17.56 | gpu (1) | 17.33 | 1.013 [1.011, 1.041] | passed | cublas-pinned (1) | 19.86 | 0.884 [0.882, 0.911] |
| norm | large | 28.35 | gpu (1) | 27.4 | 1.035 [1.005, 1.078] | passed | cublas-pinned (1) | 122.4 | 0.232 [0.226, 0.250] |
| complexf64 | large | 700.7 | gpu (1) | 699 | 1.002 [0.995, 1.003] | passed | cublas-pinned (1) | 866.2 | 0.809 [0.804, 0.809] |
| transpose | large | 186.9 | fixed (12) | 195.6 | 0.955 [0.801, 1.180] | unverified | ndarray (1) | 773.6 | 0.242 [0.223, 0.294] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.057 [0.659, 1.069] | unverified | 1.209 [1.197, 1.235] | failed |
| strided | small | 1.016 [1.005, 1.036] | passed | 1.097 [1.090, 1.112] | failed |
| sparse | small | 1.053 [1.022, 1.071] | unverified | 1.164 [1.130, 1.171] | failed |
| particles | small | 1.072 [1.039, 1.524] | unverified | 1.275 [1.257, 1.334] | failed |
| field | small | 1.097 [1.087, 1.294] | failed | 1.436 [1.284, 1.535] | failed |
| graph | small | 1.178 [1.145, 1.240] | failed | 2.148 [2.027, 2.273] | failed |
| contract | small | 1.048 [1.034, 1.053] | unverified | 1.160 [0.695, 1.176] | unverified |
| checkpoint | small | 1.014 [0.943, 1.038] | passed | 1.109 [0.924, 1.114] | unverified |
| map | small | 1.126 [1.114, 1.178] | failed | 1.186 [1.127, 1.497] | failed |
| stencil | small | 1.097 [1.048, 1.102] | unverified | 1.328 [1.266, 1.365] | failed |
| convolution | small | 1.289 [1.040, 1.848] | unverified | 1.122 [0.785, 1.335] | unverified |
| sum | small | 1.243 [1.150, 1.251] | failed | 1.947 [1.772, 1.969] | failed |
| densef32 | small | 1.030 [0.995, 1.060] | unverified | 1.200 [1.164, 1.226] | failed |
| batchf64 | small | 1.053 [1.023, 1.058] | unverified | 1.183 [1.163, 1.218] | failed |
| batchmvf64 | small | 1.057 [1.022, 1.066] | unverified | 1.219 [1.197, 1.244] | failed |
| family | small | 1.079 [1.055, 1.142] | failed | 1.233 [1.142, 1.259] | failed |
| add | small | 1.319 [1.309, 1.428] | failed | 1.685 [1.571, 1.689] | failed |
| dot | small | 1.329 [1.290, 1.376] | failed | 2.406 [2.069, 2.418] | failed |
| norm | small | 1.083 [1.057, 1.122] | failed | 1.312 [1.257, 1.391] | failed |
| complexf64 | small | 1.052 [0.885, 1.083] | unverified | 1.172 [1.137, 1.186] | failed |
| transpose | small | 1.066 [1.025, 1.496] | unverified | 1.193 [0.880, 1.225] | unverified |
| dense | medium | 0.793 [0.029, 1.082] | unverified | 1.487 [0.947, 33.496] | unverified |
| strided | medium | 1.018 [0.887, 1.545] | unverified | 0.971 [0.751, 1.123] | unverified |
| sparse | medium | 1.003 [0.885, 1.031] | passed | 1.083 [1.056, 1.163] | failed |
| particles | medium | 1.165 [0.802, 3.992] | unverified | 1.196 [0.328, 1.339] | unverified |
| field | medium | 1.018 [1.010, 1.019] | passed | 1.103 [1.102, 1.125] | failed |
| graph | medium | 1.171 [1.169, 1.421] | failed | 2.506 [2.383, 2.597] | failed |
| contract | medium | 1.004 [0.995, 1.186] | unverified | 1.022 [0.863, 1.030] | unverified |
| checkpoint | medium | 1.003 [0.998, 1.005] | passed | 1.010 [1.007, 1.015] | passed |
| map | medium | 1.033 [0.995, 1.036] | passed | 1.016 [0.977, 1.029] | unverified |
| stencil | medium | 1.031 [1.008, 1.048] | passed | 1.041 [1.027, 1.076] | failed |
| convolution | medium | 1.021 [1.017, 1.025] | passed | 1.066 [1.062, 1.076] | failed |
| sum | medium | 0.919 [0.755, 1.007] | passed | 1.062 [1.014, 1.100] | unverified |
| densef32 | medium | 1.000 [0.015, 1.141] | unverified | 0.824 [0.556, 52.361] | unverified |
| batchf64 | medium | 0.942 [0.859, 1.040] | passed | 1.051 [1.027, 1.254] | failed |
| batchmvf64 | medium | 1.102 [1.002, 1.188] | unverified | 0.965 [0.939, 1.246] | unverified |
| family | medium | 0.970 [0.957, 1.350] | unverified | 1.022 [0.588, 1.027] | unverified |
| add | medium | 1.396 [0.139, 2.632] | unverified | 0.959 [0.696, 1.075] | unverified |
| dot | medium | 0.991 [0.988, 1.004] | passed | 1.025 [1.011, 1.039] | unverified |
| norm | medium | 1.008 [0.991, 1.013] | passed | 1.025 [1.010, 1.852] | unverified |
| complexf64 | medium | 0.955 [0.776, 1.108] | unverified | 0.961 [0.781, 1.810] | unverified |
| transpose | medium | 1.010 [0.994, 1.014] | passed | 0.998 [0.994, 1.011] | passed |
| dense | large | 0.977 [0.864, 1.063] | unverified | 0.925 [0.862, 1.122] | unverified |
| strided | large | 0.971 [0.939, 1.108] | unverified | 1.171 [1.012, 1.220] | unverified |
| sparse | large | 1.109 [0.969, 5.560] | unverified | 0.961 [0.826, 1.513] | unverified |
| particles | large | 0.621 [0.480, 1.038] | passed | 2.108 [1.036, 2.525] | failed |
| field | large | 0.761 [0.513, 0.971] | passed | 1.219 [0.692, 1.675] | unverified |
| graph | large | 1.168 [1.147, 1.257] | failed | 2.510 [2.371, 2.544] | failed |
| contract | large | 1.038 [0.994, 1.108] | unverified | 1.073 [1.001, 1.105] | unverified |
| checkpoint | large | 1.000 [0.999, 1.006] | passed | 1.001 [0.990, 1.008] | passed |
| map | large | 0.889 [0.755, 1.023] | passed | 1.134 [1.003, 1.342] | unverified |
| stencil | large | 0.997 [0.606, 1.073] | unverified | 0.632 [0.590, 1.113] | unverified |
| convolution | large | 1.163 [0.742, 1.475] | unverified | 0.918 [0.775, 1.448] | unverified |
| sum | large | 0.907 [0.847, 0.999] | passed | 1.019 [0.949, 1.043] | unverified |
| densef32 | large | 1.158 [0.815, 1.400] | unverified | 0.988 [0.754, 1.457] | unverified |
| batchf64 | large | 1.165 [0.997, 1.559] | unverified | 0.857 [0.624, 1.169] | unverified |
| batchmvf64 | large | 0.991 [0.833, 1.052] | unverified | 0.999 [0.957, 1.024] | unverified |
| family | large | 0.991 [0.773, 1.002] | passed | 1.014 [0.965, 1.020] | passed |
| add | large | 0.735 [0.657, 1.761] | unverified | 1.509 [1.020, 1.672] | unverified |
| dot | large | 0.907 [0.797, 1.023] | passed | 1.002 [0.827, 1.032] | unverified |
| norm | large | 0.942 [0.740, 0.978] | passed | 1.005 [0.887, 1.185] | unverified |
| complexf64 | large | 1.076 [0.952, 1.509] | unverified | 0.952 [0.726, 1.031] | unverified |
| transpose | large | 1.074 [0.927, 1.126] | unverified | 0.958 [0.833, 1.005] | passed |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 7.337 | 7.200 | 8.172 |
| integrators | 9.054 | 8.943 | 9.624 |
| fields | 181.478 | 179.168 | 191.020 |
| stochastic | 59.426 | 58.406 | 63.813 |
| network | 18.146 | 17.016 | 28.739 |
| discrete | 12.380 | 11.885 | 17.154 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
