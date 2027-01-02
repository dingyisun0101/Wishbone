# Wishbone benchmark report

Revision `9fb244418cf14bd7ef5734fce89079ef8d2cc24c`. CPU and CUDA, up to 12 CPU workers.
174 correctness checks, 2940 timed processes and 172 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,563 entries. 915 of 915 executable entries passed in 479 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,648 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 711 | 711 | 711 |
| Functions | 10 | 10 | 10 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 138 | 138 | 138 |
| Constants | 54 | 54 | 54 |

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Sustained performance

**Timing outcome — passed.** 21 passed, 0 failed and 0 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 241.21 | faer (12) | 250.98 | 0.9611 [0.9150, 0.9635] | passed |
| strided | 240.73 | faer (12) | 254.48 | 0.9460 [0.9055, 0.9531] | passed |
| sparse | 8.8144 | rust-stencil (12) | 13.465 | 0.6546 [0.6522, 0.6586] | passed |
| particles | 111.99 | rust (1) | 215.75 | 0.5191 [0.5157, 0.5239] | passed |
| field | 11.884 | rust (12) | 13.295 | 0.8939 [0.8899, 0.8991] | passed |
| graph | 0.28263 | rust (1) | 18.957 | 0.0149 [0.0148, 0.0150] | passed |
| contract | 26.172 | faer (12) | 49.517 | 0.5285 [0.5198, 0.5306] | passed |
| checkpoint | 1682.5 | rust (1) | 1732.8 | 0.9710 [0.9633, 0.9731] | passed |
| map | 3.3168 | rust (12) | 9.0618 | 0.3660 [0.3587, 0.3706] | passed |
| stencil | 4.5055 | rust (12) | 13.296 | 0.3389 [0.3356, 0.3402] | passed |
| convolution | 4.4965 | rust (12) | 13.334 | 0.3372 [0.3349, 0.3397] | passed |
| sum | 14.784 | ndarray (1) | 113.53 | 0.1302 [0.1278, 0.1309] | passed |
| densef32 | 67.278 | cublas-pinned (1) | 66.159 | 1.0169 [1.0151, 1.0183] | passed |
| batchf64 | 134.04 | faer (12) | 188.45 | 0.7113 [0.6951, 0.7247] | passed |
| batchmvf64 | 26.288 | cublas-pinned (1) | 29.02 | 0.9059 [0.8811, 0.9128] | passed |
| family | 142 | rust (1) | 326.01 | 0.4356 [0.4328, 0.4393] | passed |
| add | 15.731 | rust (1) | 127.68 | 0.1232 [0.1220, 0.1272] | passed |
| dot | 17.441 | cublas-pinned (1) | 19.355 | 0.9011 [0.8303, 0.9470] | passed |
| norm | 28.291 | cublas-pinned (1) | 116.14 | 0.2436 [0.2423, 0.2444] | passed |
| complexf64 | 699.55 | faer (12) | 781.47 | 0.8952 [0.8926, 0.8965] | passed |
| transpose | 149.01 | ndarray (1) | 593.33 | 0.2511 [0.2504, 0.2529] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 27 | 33 | 3 |
| Dispatch | 1.05 | 40 | 10 | 13 |
| Collection | 1.02 | 16 | 30 | 17 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 30 | 31 | 2 |
| Dispatch | 1.05 | 40 | 10 | 13 |
| Collection | 1.02 | 18 | 27 | 18 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.482 | faer (12) | 0.07132 | 6.758 [6.647, 7.326] | failed | faer (12) | 0.07132 | 6.758 [6.647, 7.326] |
| strided | small | 0.8366 | ndarray (1) | 0.09297 | 8.998 [8.990, 9.047] | failed | ndarray (1) | 0.09297 | 8.998 [8.990, 9.047] |
| sparse | small | 1.062 | rust-stencil (12) | 0.04471 | 23.760 [23.376, 24.014] | failed | rust-stencil (12) | 0.04471 | 23.760 [23.376, 24.014] |
| particles | small | 0.9914 | rust (1) | 0.007055 | 140.521 [139.125, 143.006] | failed | rust (1) | 0.007055 | 140.521 [139.125, 143.006] |
| field | small | 1.049 | rust (1) | 0.007074 | 148.243 [147.748, 148.668] | failed | rust (1) | 0.007074 | 148.243 [147.748, 148.668] |
| graph | small | 0.4668 | rust (1) | 0.03072 | 15.194 [8.957, 28.205] | failed | rust (1) | 0.03072 | 15.194 [8.957, 28.205] |
| contract | small | 0.5996 | rust (1) | 0.0247 | 24.272 [22.939, 31.682] | failed | rust (1) | 0.0247 | 24.272 [22.939, 31.682] |
| checkpoint | small | 4.37 | rust (1) | 2.598 | 1.682 [1.677, 1.687] | failed | rust (1) | 2.598 | 1.682 [1.677, 1.687] |
| map | small | 0.1364 | ndarray (1) | 0.002987 | 45.662 [44.997, 54.022] | failed | ndarray (1) | 0.002987 | 45.662 [44.997, 54.022] |
| stencil | small | 0.3183 | rust (1) | 0.007226 | 44.045 [37.528, 45.250] | failed | rust (1) | 0.007226 | 44.045 [37.528, 45.250] |
| convolution | small | 0.3181 | rust (1) | 0.00714 | 44.555 [43.244, 51.369] | failed | rust (1) | 0.00714 | 44.555 [43.244, 51.369] |
| sum | small | 0.1627 | rust (1) | 0.002632 | 61.806 [46.198, 63.470] | failed | rust (1) | 0.002632 | 61.806 [46.198, 63.470] |
| densef32 | small | 0.4799 | ndarray (1) | 0.05018 | 9.563 [9.346, 12.242] | failed | ndarray (1) | 0.05018 | 9.563 [9.346, 12.242] |
| batchf64 | small | 0.6477 | rust (1) | 0.131 | 4.945 [2.258, 5.150] | failed | rust (1) | 0.131 | 4.945 [2.258, 5.150] |
| batchmvf64 | small | 0.5264 | rust (1) | 0.05662 | 9.297 [6.976, 9.475] | failed | rust (1) | 0.05662 | 9.297 [6.976, 9.475] |
| family | small | 0.3839 | rust (1) | 0.0315 | 12.187 [6.145, 13.284] | failed | rust (1) | 0.0315 | 12.187 [6.145, 13.284] |
| add | small | 0.1484 | rust (1) | 0.002771 | 53.543 [51.737, 54.475] | failed | rust (1) | 0.002771 | 53.543 [51.737, 54.475] |
| dot | small | 0.1387 | ndarray (1) | 0.004144 | 33.470 [28.295, 33.553] | failed | ndarray (1) | 0.004144 | 33.470 [28.295, 33.553] |
| norm | small | 0.3646 | ndarray (1) | 0.003909 | 93.270 [92.143, 94.000] | failed | ndarray (1) | 0.003909 | 93.270 [92.143, 94.000] |
| complexf64 | small | 0.5498 | faer (12) | 0.08149 | 6.747 [3.347, 6.786] | failed | faer (12) | 0.08149 | 6.747 [3.347, 6.786] |
| transpose | small | 0.5116 | transpose (1) | 0.02784 | 18.376 [18.269, 18.518] | failed | transpose (1) | 0.02784 | 18.376 [18.269, 18.518] |
| dense | medium | 24.3 | faer (12) | 21.91 | 1.109 [1.090, 1.124] | unverified | faer (12) | 21.91 | 1.109 [1.090, 1.124] |
| strided | medium | 30.32 | gpu (1) | 26.89 | 1.127 [1.121, 1.140] | failed | faer (12) | 28.45 | 1.066 [1.038, 1.082] |
| sparse | medium | 2.519 | fixed (12) | 2.336 | 1.078 [1.068, 1.084] | passed | rust-stencil (12) | 5.076 | 0.496 [0.471, 0.502] |
| particles | medium | 21.21 | rust (1) | 12.99 | 1.632 [1.570, 1.667] | failed | rust (1) | 12.99 | 1.632 [1.570, 1.667] |
| field | medium | 4.013 | ndarray (1) | 1.327 | 3.025 [3.012, 3.036] | failed | ndarray (1) | 1.327 | 3.025 [3.012, 3.036] |
| graph | medium | 0.4335 | fixed (12) | 0.1763 | 2.460 [2.453, 2.479] | failed | rust (1) | 1.191 | 0.364 [0.334, 0.365] |
| contract | medium | 8.204 | faer (12) | 6.568 | 1.249 [1.245, 1.253] | failed | faer (12) | 6.568 | 1.249 [1.245, 1.253] |
| checkpoint | medium | 56.67 | rust (1) | 54.97 | 1.031 [1.028, 1.034] | passed | rust (1) | 54.97 | 1.031 [1.028, 1.034] |
| map | medium | 0.8919 | ndarray (1) | 0.782 | 1.141 [1.132, 1.150] | failed | ndarray (1) | 0.782 | 1.141 [1.132, 1.150] |
| stencil | medium | 1.473 | ndarray (1) | 1.332 | 1.106 [1.072, 1.110] | unverified | ndarray (1) | 1.332 | 1.106 [1.072, 1.110] |
| convolution | medium | 1.487 | ndarray (1) | 1.38 | 1.077 [1.070, 1.084] | passed | ndarray (1) | 1.38 | 1.077 [1.070, 1.084] |
| sum | medium | 4.514 | ndarray (1) | 4.272 | 1.057 [1.054, 1.058] | passed | ndarray (1) | 4.272 | 1.057 [1.054, 1.058] |
| densef32 | medium | 20.51 | cublas-pinned (1) | 19.56 | 1.049 [1.047, 1.050] | passed | cublas-pinned (1) | 19.56 | 1.049 [1.047, 1.050] |
| batchf64 | medium | 37.03 | fixed (12) | 36.13 | 1.025 [1.020, 1.035] | passed | faer (12) | 156.2 | 0.237 [0.236, 0.240] |
| batchmvf64 | medium | 29.95 | fixed (12) | 29.69 | 1.009 [1.003, 1.012] | passed | cublas-pinned (1) | 101.6 | 0.295 [0.284, 0.308] |
| family | medium | 19.3 | rust (1) | 16.07 | 1.201 [1.173, 1.206] | failed | rust (1) | 16.07 | 1.201 [1.173, 1.206] |
| add | medium | 2.321 | fixed (12) | 2.055 | 1.129 [1.105, 1.164] | failed | ndarray (1) | 4.376 | 0.530 [0.527, 0.535] |
| dot | medium | 7.974 | ndarray (1) | 7.729 | 1.032 [1.010, 1.048] | passed | ndarray (1) | 7.729 | 1.032 [1.009, 1.048] |
| norm | medium | 8.55 | ndarray (1) | 5.986 | 1.428 [1.425, 1.432] | failed | ndarray (1) | 5.986 | 1.428 [1.425, 1.432] |
| complexf64 | medium | 56.18 | faer (12) | 50.82 | 1.105 [1.102, 1.108] | failed | faer (12) | 50.82 | 1.105 [1.102, 1.108] |
| transpose | medium | 5.218 | ndarray (1) | 4.693 | 1.112 [1.106, 1.118] | failed | ndarray (1) | 4.693 | 1.112 [1.106, 1.118] |
| dense | large | 230.6 | gpu (1) | 230.1 | 1.002 [0.956, 1.005] | passed | faer (12) | 251 | 0.919 [0.915, 0.920] |
| strided | large | 230.6 | gpu (1) | 230.2 | 1.001 [0.995, 1.002] | passed | faer (12) | 254.5 | 0.906 [0.903, 0.908] |
| sparse | large | 8.796 | fixed (12) | 8.773 | 1.003 [0.995, 1.015] | passed | rust-stencil (12) | 13.47 | 0.653 [0.646, 0.660] |
| particles | large | 111.6 | fixed (12) | 109.1 | 1.023 [1.020, 1.024] | passed | rust (1) | 215.7 | 0.517 [0.514, 0.521] |
| field | large | 12.12 | fixed (12) | 11.64 | 1.041 [1.034, 1.053] | passed | rust (12) | 13.3 | 0.911 [0.905, 0.921] |
| graph | large | 0.4416 | fixed (12) | 0.1775 | 2.488 [2.065, 2.576] | failed | rust (1) | 18.96 | 0.023 [0.023, 0.024] |
| contract | large | 26.11 | fixed (12) | 25.82 | 1.011 [1.003, 1.016] | passed | faer (12) | 49.52 | 0.527 [0.524, 0.529] |
| checkpoint | large | 1683 | fixed (12) | 1682 | 1.001 [1.000, 1.001] | passed | rust (1) | 1733 | 0.971 [0.964, 0.972] |
| map | large | 3.285 | fixed (12) | 3.271 | 1.004 [0.981, 1.019] | passed | rust (12) | 9.062 | 0.363 [0.357, 0.366] |
| stencil | large | 4.496 | fixed (12) | 4.511 | 0.997 [0.993, 1.006] | passed | rust (12) | 13.3 | 0.338 [0.336, 0.343] |
| convolution | large | 4.524 | fixed (12) | 4.564 | 0.991 [0.898, 1.004] | passed | rust (12) | 13.33 | 0.339 [0.337, 0.341] |
| sum | large | 14.78 | gpu (1) | 14.56 | 1.015 [1.005, 1.023] | passed | ndarray (1) | 113.5 | 0.130 [0.128, 0.131] |
| densef32 | large | 67.25 | gpu (1) | 66.1 | 1.017 [1.013, 1.031] | passed | cublas-pinned (1) | 66.16 | 1.017 [1.013, 1.017] |
| batchf64 | large | 145.7 | fixed (12) | 135.6 | 1.075 [1.019, 1.233] | unverified | faer (12) | 188.5 | 0.773 [0.725, 0.893] |
| batchmvf64 | large | 26.32 | gpu (1) | 25.92 | 1.015 [1.006, 1.017] | passed | cublas-pinned (1) | 29.02 | 0.907 [0.883, 0.911] |
| family | large | 140.4 | fixed (12) | 141.9 | 0.990 [0.986, 0.995] | passed | rust (1) | 326 | 0.431 [0.428, 0.435] |
| add | large | 16 | fixed (12) | 15.62 | 1.024 [1.011, 1.057] | passed | rust (1) | 127.7 | 0.125 [0.124, 0.129] |
| dot | large | 17.48 | gpu (1) | 17.26 | 1.012 [1.009, 1.014] | passed | cublas-pinned (1) | 19.36 | 0.903 [0.884, 0.940] |
| norm | large | 28.19 | gpu (1) | 27.26 | 1.034 [1.004, 1.069] | passed | cublas-pinned (1) | 116.1 | 0.243 [0.228, 0.245] |
| complexf64 | large | 699.8 | gpu (1) | 698.3 | 1.002 [1.000, 1.002] | passed | faer (12) | 781.5 | 0.896 [0.893, 0.896] |
| transpose | large | 149.1 | fixed (12) | 148.8 | 1.002 [0.994, 1.016] | passed | ndarray (1) | 593.3 | 0.251 [0.249, 0.253] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.059 [1.045, 1.070] | unverified | 1.194 [1.181, 1.215] | failed |
| strided | small | 1.036 [1.033, 1.046] | passed | 1.103 [1.075, 1.118] | failed |
| sparse | small | 1.063 [1.049, 1.069] | unverified | 1.162 [1.141, 1.196] | failed |
| particles | small | 1.082 [1.055, 1.111] | failed | 1.266 [1.254, 1.290] | failed |
| field | small | 1.083 [1.071, 1.094] | failed | 1.467 [1.455, 1.482] | failed |
| graph | small | 1.166 [1.149, 1.180] | failed | 2.328 [2.311, 2.366] | failed |
| contract | small | 1.037 [1.034, 1.045] | passed | 1.152 [1.138, 1.174] | failed |
| checkpoint | small | 1.019 [1.013, 1.025] | passed | 1.104 [1.097, 1.107] | failed |
| map | small | 1.155 [1.148, 1.159] | failed | 1.073 [1.061, 1.797] | failed |
| stencil | small | 1.071 [1.056, 1.108] | failed | 1.332 [1.294, 1.358] | failed |
| convolution | small | 1.093 [1.056, 1.095] | failed | 1.379 [1.321, 1.574] | failed |
| sum | small | 1.226 [1.138, 1.255] | failed | 1.863 [1.796, 2.424] | failed |
| densef32 | small | 1.061 [1.020, 1.084] | unverified | 1.191 [1.159, 1.295] | failed |
| batchf64 | small | 1.041 [1.024, 1.045] | passed | 1.236 [1.204, 1.303] | failed |
| batchmvf64 | small | 1.048 [1.022, 1.065] | unverified | 1.204 [1.171, 1.282] | failed |
| family | small | 1.053 [1.043, 1.068] | unverified | 1.259 [1.238, 1.715] | failed |
| add | small | 1.317 [0.717, 1.326] | unverified | 1.671 [1.644, 1.800] | failed |
| dot | small | 1.287 [1.248, 1.318] | failed | 2.420 [2.157, 2.692] | failed |
| norm | small | 1.065 [0.629, 1.069] | unverified | 1.265 [1.259, 1.533] | failed |
| complexf64 | small | 1.047 [0.893, 1.054] | unverified | 1.171 [1.150, 1.214] | failed |
| transpose | small | 1.064 [0.789, 1.076] | unverified | 1.198 [1.181, 1.243] | failed |
| dense | medium | 0.978 [0.967, 1.024] | passed | 1.024 [0.991, 1.038] | unverified |
| strided | medium | 0.999 [0.985, 1.008] | passed | 1.015 [1.009, 1.022] | unverified |
| sparse | medium | 1.021 [1.018, 1.027] | passed | 1.244 [1.084, 1.742] | failed |
| particles | medium | 0.994 [0.971, 1.014] | passed | 1.029 [1.016, 1.043] | unverified |
| field | medium | 1.012 [1.009, 1.017] | passed | 1.105 [1.100, 1.107] | failed |
| graph | medium | 1.192 [1.188, 1.196] | failed | 2.491 [2.455, 2.609] | failed |
| contract | medium | 1.001 [1.000, 1.004] | passed | 1.011 [1.010, 1.013] | passed |
| checkpoint | medium | 1.001 [0.999, 1.004] | passed | 1.009 [1.005, 1.010] | passed |
| map | medium | 1.028 [1.024, 1.031] | passed | 1.065 [1.012, 1.505] | unverified |
| stencil | medium | 1.014 [1.004, 1.022] | passed | 1.044 [1.041, 1.050] | failed |
| convolution | medium | 1.022 [1.007, 1.028] | passed | 1.071 [1.065, 1.083] | failed |
| sum | medium | 1.004 [1.003, 1.005] | passed | 1.019 [1.015, 1.062] | unverified |
| densef32 | medium | 1.001 [0.993, 1.035] | passed | 1.005 [0.973, 1.010] | passed |
| batchf64 | medium | 0.990 [0.986, 0.996] | passed | 1.024 [1.018, 1.026] | unverified |
| batchmvf64 | medium | 1.002 [0.999, 1.007] | passed | 1.012 [1.007, 1.017] | passed |
| family | medium | 0.998 [0.995, 1.005] | passed | 1.006 [1.000, 1.009] | passed |
| add | medium | 1.014 [0.996, 1.024] | passed | 1.051 [1.020, 1.080] | failed |
| dot | medium | 1.001 [1.000, 1.003] | passed | 1.009 [1.008, 1.011] | passed |
| norm | medium | 1.003 [1.002, 1.004] | passed | 1.025 [1.022, 1.046] | failed |
| complexf64 | medium | 0.999 [0.992, 1.007] | passed | 1.008 [1.001, 1.016] | passed |
| transpose | medium | 1.006 [0.927, 1.011] | passed | 1.006 [0.998, 1.099] | unverified |
| dense | large | 1.128 [1.006, 1.214] | unverified | 0.960 [0.917, 1.056] | unverified |
| strided | large | 1.022 [0.925, 1.076] | unverified | 0.917 [0.881, 0.998] | passed |
| sparse | large | 1.007 [1.000, 1.014] | passed | 1.016 [1.009, 1.026] | unverified |
| particles | large | 1.005 [1.002, 1.011] | passed | 1.002 [1.000, 1.004] | passed |
| field | large | 1.011 [1.005, 1.017] | passed | 1.061 [1.057, 1.066] | failed |
| graph | large | 1.192 [1.185, 1.423] | failed | 2.482 [2.054, 2.497] | failed |
| contract | large | 1.000 [0.997, 1.005] | passed | 1.015 [1.009, 1.019] | passed |
| checkpoint | large | 1.000 [0.999, 1.001] | passed | 1.000 [0.999, 1.002] | passed |
| map | large | 1.005 [0.992, 1.024] | passed | 0.996 [0.988, 1.005] | passed |
| stencil | large | 1.002 [0.993, 1.008] | passed | 1.018 [1.009, 1.024] | unverified |
| convolution | large | 0.983 [0.959, 1.070] | unverified | 1.012 [0.919, 1.029] | unverified |
| sum | large | 0.997 [0.985, 1.006] | passed | 1.023 [1.012, 1.033] | unverified |
| densef32 | large | 0.997 [0.829, 1.096] | unverified | 0.909 [0.806, 0.994] | passed |
| batchf64 | large | 0.987 [0.869, 1.003] | passed | 0.988 [0.967, 1.033] | unverified |
| batchmvf64 | large | 1.012 [0.998, 1.034] | passed | 0.997 [0.978, 1.007] | passed |
| family | large | 1.002 [0.997, 1.006] | passed | 0.993 [0.987, 0.997] | passed |
| add | large | 0.988 [0.984, 0.995] | passed | 1.018 [1.004, 1.048] | unverified |
| dot | large | 0.990 [0.981, 1.008] | passed | 1.019 [1.007, 1.026] | unverified |
| norm | large | 1.011 [0.992, 1.025] | passed | 1.010 [0.994, 1.033] | unverified |
| complexf64 | large | 0.997 [0.980, 1.010] | passed | 1.012 [0.990, 1.079] | unverified |
| transpose | large | 0.998 [0.989, 1.010] | passed | 1.001 [0.998, 1.008] | passed |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 12.966 | 12.751 | 15.050 |
| integrators | 13.524 | 13.445 | 16.042 |
| fields | 833.233 | 306.705 | 1109.937 |
| stochastic | 127.139 | 124.996 | 136.051 |
| network | 37.711 | 35.948 | 44.862 |
| discrete | 26.956 | 25.920 | 36.095 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
