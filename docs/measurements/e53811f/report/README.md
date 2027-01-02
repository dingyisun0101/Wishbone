# Wishbone benchmark report

Revision `e53811f77cf562108616de3b170eb384b5396321`. CPU and CUDA, up to 12 CPU workers.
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

**Timing outcome — unverified.** 20 passed, 0 failed and 1 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 235.57 | faer (12) | 247.62 | 0.9514 [0.8569, 0.9785] | passed |
| strided | 239.83 | faer (12) | 253.8 | 0.9450 [0.9072, 0.9632] | passed |
| sparse | 8.8966 | rust-stencil (12) | 13.555 | 0.6563 [0.6470, 0.9367] | passed |
| particles | 111.52 | rust (1) | 226.07 | 0.4933 [0.4863, 0.5146] | passed |
| field | 11.808 | rust (12) | 13.897 | 0.8496 [0.8009, 0.8573] | passed |
| graph | 0.28651 | rust (1) | 18.862 | 0.0152 [0.0148, 0.0155] | passed |
| contract | 26.091 | faer (12) | 50.563 | 0.5160 [0.5143, 0.6922] | passed |
| checkpoint | 1685 | rust (1) | 1733.1 | 0.9722 [0.9681, 0.9725] | passed |
| map | 3.2917 | rust (12) | 9.169 | 0.3590 [0.3546, 0.3684] | passed |
| stencil | 4.57 | rust (12) | 13.757 | 0.3322 [0.3052, 0.3350] | passed |
| convolution | 4.5292 | rust (12) | 13.555 | 0.3341 [0.2868, 0.3371] | passed |
| sum | 14.79 | ndarray (1) | 113.68 | 0.1301 [0.1291, 0.1305] | passed |
| densef32 | 67.181 | cublas-pinned (1) | 66.069 | 1.0168 [1.0069, 1.0225] | passed |
| batchf64 | 138.44 | faer (12) | 197.03 | 0.7026 [0.6803, 0.7276] | passed |
| batchmvf64 | 30.815 | cublas-pinned (1) | 32.288 | 0.9544 [0.9082, 1.1807] | unverified |
| family | 141.1 | rust (1) | 326.06 | 0.4327 [0.4313, 0.4785] | passed |
| add | 15.931 | rust (1) | 128.32 | 0.1242 [0.1223, 0.5005] | passed |
| dot | 17.406 | cublas-pinned (1) | 19.865 | 0.8762 [0.8234, 0.8800] | passed |
| norm | 28.224 | cublas-pinned (1) | 120.59 | 0.2340 [0.2338, 0.2435] | passed |
| complexf64 | 700.02 | faer (12) | 781.57 | 0.8957 [0.8058, 0.9221] | passed |
| transpose | 151.38 | ndarray (1) | 601.93 | 0.2515 [0.2479, 0.2716] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 26 | 34 | 3 |
| Dispatch | 1.05 | 37 | 11 | 15 |
| Collection | 1.02 | 12 | 29 | 22 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 25 | 31 | 7 |
| Dispatch | 1.05 | 37 | 11 | 15 |
| Collection | 1.02 | 14 | 26 | 23 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4908 | faer (12) | 0.0713 | 6.884 [5.688, 7.586] | failed | faer (12) | 0.0713 | 6.884 [5.688, 7.586] |
| strided | small | 0.8325 | ndarray (1) | 0.09299 | 8.953 [8.900, 9.000] | failed | ndarray (1) | 0.09299 | 8.953 [8.900, 9.000] |
| sparse | small | 1.064 | rust-stencil (12) | 0.04489 | 23.695 [23.561, 23.897] | failed | rust-stencil (12) | 0.04489 | 23.695 [23.561, 23.897] |
| particles | small | 1.004 | rust (1) | 0.006956 | 144.270 [140.641, 145.176] | failed | rust (1) | 0.006956 | 144.270 [140.641, 145.176] |
| field | small | 1.035 | rust (1) | 0.007058 | 146.683 [146.385, 176.421] | failed | rust (1) | 0.007058 | 146.683 [146.385, 176.421] |
| graph | small | 0.474 | rust (1) | 0.03612 | 13.124 [9.031, 28.407] | failed | rust (1) | 0.03612 | 13.124 [9.031, 28.407] |
| contract | small | 0.6072 | rust (1) | 0.03463 | 17.533 [15.714, 19.203] | failed | rust (1) | 0.03463 | 17.533 [15.714, 19.203] |
| checkpoint | small | 4.278 | rust (1) | 2.578 | 1.660 [1.651, 1.677] | failed | rust (1) | 2.578 | 1.660 [1.651, 1.677] |
| map | small | 0.1366 | ndarray (1) | 0.00299 | 45.677 [45.539, 45.811] | failed | ndarray (1) | 0.00299 | 45.677 [45.539, 45.811] |
| stencil | small | 0.3156 | rust (1) | 0.007076 | 44.603 [44.189, 44.696] | failed | rust (1) | 0.007076 | 44.603 [44.189, 44.696] |
| convolution | small | 0.3147 | rust (1) | 0.007161 | 43.943 [40.675, 44.216] | failed | rust (1) | 0.007161 | 43.943 [40.675, 44.216] |
| sum | small | 0.1628 | rust (1) | 0.002752 | 59.154 [46.831, 60.444] | failed | rust (1) | 0.002752 | 59.154 [46.831, 60.444] |
| densef32 | small | 0.4902 | ndarray (1) | 0.04978 | 9.848 [9.725, 11.960] | failed | ndarray (1) | 0.04978 | 9.848 [9.725, 11.960] |
| batchf64 | small | 0.6497 | rust (1) | 0.1308 | 4.968 [2.253, 5.024] | failed | rust (1) | 0.1308 | 4.968 [2.253, 5.024] |
| batchmvf64 | small | 0.5219 | rust (1) | 0.07112 | 7.338 [4.274, 8.852] | failed | rust (1) | 0.07112 | 7.338 [4.274, 8.852] |
| family | small | 0.3871 | rust (1) | 0.03106 | 12.465 [6.302, 14.786] | failed | rust (1) | 0.03106 | 12.465 [6.302, 14.786] |
| add | small | 0.1451 | rust (1) | 0.003785 | 38.345 [34.296, 52.910] | failed | rust (1) | 0.003785 | 38.345 [34.296, 52.910] |
| dot | small | 0.133 | ndarray (1) | 0.004113 | 32.328 [32.153, 38.903] | failed | ndarray (1) | 0.004113 | 32.328 [32.153, 38.903] |
| norm | small | 0.3637 | ndarray (1) | 0.003896 | 93.358 [91.847, 93.754] | failed | ndarray (1) | 0.003896 | 93.358 [91.847, 93.754] |
| complexf64 | small | 0.5381 | faer (12) | 0.08066 | 6.671 [6.623, 6.718] | failed | faer (12) | 0.08066 | 6.671 [6.623, 6.718] |
| transpose | small | 0.5087 | transpose (1) | 0.02775 | 18.334 [15.300, 18.442] | failed | transpose (1) | 0.02775 | 18.334 [15.300, 18.442] |
| dense | medium | 24.61 | faer (12) | 21.41 | 1.149 [1.136, 1.163] | failed | faer (12) | 21.41 | 1.149 [1.136, 1.163] |
| strided | medium | 30.49 | gpu (1) | 27.01 | 1.129 [1.125, 1.133] | failed | faer (12) | 28.23 | 1.080 [1.076, 1.089] |
| sparse | medium | 2.513 | fixed (12) | 2.335 | 1.077 [1.067, 1.090] | passed | rust-stencil (12) | 5.103 | 0.493 [0.484, 0.500] |
| particles | medium | 21.14 | rust (1) | 12.85 | 1.645 [1.590, 1.664] | failed | rust (1) | 12.85 | 1.645 [1.590, 1.664] |
| field | medium | 4.012 | ndarray (1) | 1.332 | 3.012 [2.890, 3.028] | failed | ndarray (1) | 1.332 | 3.012 [2.890, 3.028] |
| graph | medium | 0.4372 | fixed (12) | 0.1745 | 2.505 [2.438, 2.518] | failed | rust (1) | 1.19 | 0.367 [0.362, 0.369] |
| contract | medium | 8.206 | faer (12) | 6.56 | 1.251 [1.247, 1.256] | failed | faer (12) | 6.56 | 1.251 [1.247, 1.256] |
| checkpoint | medium | 56.72 | rust (1) | 55.02 | 1.031 [1.029, 1.032] | passed | rust (1) | 55.02 | 1.031 [1.029, 1.032] |
| map | medium | 0.8869 | ndarray (1) | 0.7339 | 1.208 [1.201, 1.212] | failed | ndarray (1) | 0.7339 | 1.208 [1.201, 1.212] |
| stencil | medium | 1.485 | ndarray (1) | 1.337 | 1.110 [1.067, 1.116] | unverified | ndarray (1) | 1.337 | 1.110 [1.067, 1.116] |
| convolution | medium | 1.491 | ndarray (1) | 1.4 | 1.065 [1.060, 1.080] | passed | ndarray (1) | 1.4 | 1.065 [1.056, 1.080] |
| sum | medium | 4.516 | ndarray (1) | 4.272 | 1.057 [1.055, 1.062] | passed | ndarray (1) | 4.272 | 1.057 [1.055, 1.062] |
| densef32 | medium | 20.53 | cublas-pinned (1) | 19.6 | 1.047 [1.045, 1.058] | passed | cublas-pinned (1) | 19.6 | 1.047 [1.045, 1.058] |
| batchf64 | medium | 37.05 | fixed (12) | 36.24 | 1.022 [1.012, 1.245] | unverified | faer (12) | 155.6 | 0.238 [0.235, 0.290] |
| batchmvf64 | medium | 29.94 | fixed (12) | 29.78 | 1.005 [1.002, 1.007] | passed | cublas-pinned (1) | 97.72 | 0.306 [0.282, 0.308] |
| family | medium | 19.2 | rust (1) | 16.03 | 1.198 [1.167, 1.203] | failed | rust (1) | 16.03 | 1.198 [1.167, 1.203] |
| add | medium | 2.272 | fixed (12) | 2.027 | 1.121 [1.106, 1.135] | failed | rust (1) | 4.38 | 0.519 [0.512, 0.524] |
| dot | medium | 7.994 | ndarray (1) | 7.8 | 1.025 [1.019, 1.093] | passed | ndarray (1) | 7.8 | 1.025 [1.019, 1.093] |
| norm | medium | 8.591 | ndarray (1) | 5.968 | 1.439 [1.435, 1.444] | failed | ndarray (1) | 5.968 | 1.439 [1.435, 1.444] |
| complexf64 | medium | 56.69 | faer (12) | 50.66 | 1.119 [1.101, 1.864] | failed | faer (12) | 50.66 | 1.119 [1.101, 1.864] |
| transpose | medium | 5.253 | ndarray (1) | 4.706 | 1.116 [1.107, 1.125] | failed | ndarray (1) | 4.706 | 1.116 [1.107, 1.125] |
| dense | large | 230.6 | gpu (1) | 230.1 | 1.002 [1.001, 1.005] | passed | faer (12) | 247.6 | 0.931 [0.859, 0.933] |
| strided | large | 231.2 | gpu (1) | 230.6 | 1.003 [0.977, 1.039] | passed | faer (12) | 253.8 | 0.911 [0.908, 0.946] |
| sparse | large | 8.931 | fixed (12) | 8.768 | 1.019 [0.992, 1.039] | passed | rust-stencil (12) | 13.56 | 0.659 [0.652, 0.945] |
| particles | large | 112.6 | fixed (12) | 109.3 | 1.030 [1.025, 1.040] | passed | rust (1) | 226.1 | 0.498 [0.487, 0.520] |
| field | large | 12.11 | fixed (12) | 11.64 | 1.040 [1.031, 1.046] | passed | rust (12) | 13.9 | 0.871 [0.823, 0.880] |
| graph | large | 0.4395 | fixed (12) | 0.1761 | 2.496 [2.470, 2.536] | failed | rust (1) | 18.86 | 0.023 [0.023, 0.023] |
| contract | large | 26.28 | fixed (12) | 26.49 | 0.992 [0.875, 1.065] | passed | faer (12) | 50.56 | 0.520 [0.513, 0.697] |
| checkpoint | large | 1684 | fixed (12) | 1686 | 0.999 [0.998, 1.000] | passed | rust (1) | 1733 | 0.972 [0.968, 0.972] |
| map | large | 3.272 | fixed (12) | 3.284 | 0.996 [0.361, 1.019] | passed | rust (12) | 9.169 | 0.357 [0.350, 0.368] |
| stencil | large | 4.57 | fixed (12) | 4.532 | 1.008 [0.995, 1.023] | passed | rust (12) | 13.76 | 0.332 [0.307, 0.334] |
| convolution | large | 4.547 | fixed (12) | 5.261 | 0.864 [0.801, 0.928] | passed | rust (12) | 13.56 | 0.335 [0.285, 0.340] |
| sum | large | 14.79 | gpu (1) | 14.57 | 1.015 [1.010, 1.017] | passed | ndarray (1) | 113.7 | 0.130 [0.130, 0.131] |
| densef32 | large | 67.17 | gpu (1) | 65.55 | 1.025 [0.991, 1.033] | passed | cublas-pinned (1) | 66.07 | 1.017 [0.981, 1.023] |
| batchf64 | large | 136.5 | fixed (12) | 138.6 | 0.985 [0.923, 1.035] | passed | faer (12) | 197 | 0.693 [0.651, 0.734] |
| batchmvf64 | large | 30.83 | fixed (12) | 30.45 | 1.013 [1.009, 1.186] | unverified | cublas-pinned (1) | 32.29 | 0.955 [0.908, 1.186] |
| family | large | 140.7 | fixed (12) | 142 | 0.991 [0.987, 1.085] | passed | rust (1) | 326.1 | 0.432 [0.429, 0.501] |
| add | large | 15.93 | fixed (12) | 16.01 | 0.995 [0.746, 1.003] | passed | rust (1) | 128.3 | 0.124 [0.123, 0.414] |
| dot | large | 17.51 | gpu (1) | 17.31 | 1.012 [1.004, 1.015] | passed | cublas-pinned (1) | 19.87 | 0.882 [0.876, 0.885] |
| norm | large | 28.26 | gpu (1) | 27.35 | 1.033 [1.006, 1.086] | passed | cublas-pinned (1) | 120.6 | 0.234 [0.234, 0.246] |
| complexf64 | large | 699.9 | gpu (1) | 699.7 | 1.000 [1.000, 1.001] | passed | faer (12) | 781.6 | 0.896 [0.806, 0.901] |
| transpose | large | 149.7 | fixed (12) | 150.4 | 0.995 [0.985, 1.096] | passed | ndarray (1) | 601.9 | 0.249 [0.245, 0.271] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.043 [1.029, 1.054] | unverified | 1.222 [1.204, 1.241] | failed |
| strided | small | 1.032 [1.015, 1.047] | passed | 1.111 [1.103, 1.127] | failed |
| sparse | small | 1.052 [1.035, 1.072] | unverified | 1.168 [1.157, 1.192] | failed |
| particles | small | 1.079 [0.949, 1.094] | unverified | 1.274 [1.244, 1.295] | failed |
| field | small | 1.077 [1.063, 1.090] | failed | 1.472 [1.466, 1.488] | failed |
| graph | small | 1.149 [1.140, 1.156] | failed | 2.289 [2.225, 2.319] | failed |
| contract | small | 1.026 [1.023, 1.036] | passed | 1.162 [1.146, 1.209] | failed |
| checkpoint | small | 1.023 [1.017, 1.031] | passed | 1.106 [1.098, 1.111] | failed |
| map | small | 1.177 [1.167, 1.187] | failed | 1.099 [1.093, 1.100] | failed |
| stencil | small | 1.066 [1.043, 1.105] | unverified | 1.309 [1.281, 1.329] | failed |
| convolution | small | 1.083 [1.070, 1.097] | failed | 1.335 [1.322, 2.362] | failed |
| sum | small | 1.272 [1.260, 1.391] | failed | 1.798 [1.758, 2.363] | failed |
| densef32 | small | 1.059 [1.057, 1.069] | failed | 1.200 [1.181, 1.452] | failed |
| batchf64 | small | 1.019 [0.924, 1.048] | passed | 1.223 [1.210, 1.227] | failed |
| batchmvf64 | small | 1.081 [1.063, 1.090] | failed | 1.206 [1.190, 1.271] | failed |
| family | small | 1.045 [0.535, 1.074] | unverified | 1.264 [1.232, 1.929] | failed |
| add | small | 0.720 [0.476, 1.321] | unverified | 1.743 [1.682, 2.490] | failed |
| dot | small | 1.381 [1.299, 1.417] | failed | 1.978 [1.939, 4.481] | failed |
| norm | small | 1.061 [1.056, 1.062] | failed | 1.269 [1.262, 1.683] | failed |
| complexf64 | small | 1.047 [1.014, 1.075] | unverified | 1.172 [1.151, 1.243] | failed |
| transpose | small | 1.026 [0.736, 1.061] | unverified | 1.207 [1.181, 1.222] | failed |
| dense | medium | 1.005 [0.987, 1.035] | passed | 1.022 [1.007, 1.046] | unverified |
| strided | medium | 1.009 [0.990, 1.021] | passed | 1.015 [0.998, 1.027] | unverified |
| sparse | medium | 1.015 [0.783, 1.028] | passed | 1.083 [1.074, 1.094] | failed |
| particles | medium | 0.993 [0.987, 1.003] | passed | 1.024 [1.008, 1.032] | unverified |
| field | medium | 1.018 [1.016, 1.021] | passed | 1.104 [1.097, 1.108] | failed |
| graph | medium | 1.179 [1.176, 1.190] | failed | 2.518 [2.460, 2.623] | failed |
| contract | medium | 1.007 [1.005, 1.008] | passed | 1.007 [1.004, 1.011] | passed |
| checkpoint | medium | 1.002 [1.001, 1.003] | passed | 1.009 [1.008, 1.011] | passed |
| map | medium | 1.030 [1.028, 1.033] | passed | 1.017 [1.006, 1.160] | unverified |
| stencil | medium | 1.009 [0.998, 1.033] | passed | 1.050 [1.047, 1.057] | failed |
| convolution | medium | 1.018 [1.007, 1.031] | passed | 1.071 [1.057, 1.080] | failed |
| sum | medium | 1.004 [1.003, 1.007] | passed | 1.021 [1.015, 1.072] | unverified |
| densef32 | medium | 0.998 [0.993, 1.011] | passed | 1.005 [0.999, 1.011] | passed |
| batchf64 | medium | 1.002 [0.994, 1.007] | passed | 1.026 [1.015, 1.037] | unverified |
| batchmvf64 | medium | 1.004 [0.998, 1.008] | passed | 1.010 [1.007, 1.014] | passed |
| family | medium | 1.006 [1.000, 1.007] | passed | 1.000 [0.995, 1.008] | passed |
| add | medium | 0.994 [0.968, 1.030] | passed | 1.066 [0.993, 1.092] | unverified |
| dot | medium | 1.004 [1.002, 1.012] | passed | 1.014 [1.008, 1.015] | passed |
| norm | medium | 1.000 [0.997, 1.003] | passed | 1.025 [1.022, 1.027] | failed |
| complexf64 | medium | 0.996 [0.984, 1.004] | passed | 1.008 [1.000, 1.557] | unverified |
| transpose | medium | 1.007 [1.003, 1.010] | passed | 1.007 [1.005, 1.013] | passed |
| dense | large | 0.945 [0.870, 1.057] | unverified | 0.993 [0.871, 1.082] | unverified |
| strided | large | 1.043 [0.969, 1.265] | unverified | 1.027 [0.853, 1.232] | unverified |
| sparse | large | 0.999 [0.969, 1.013] | passed | 1.028 [1.007, 1.052] | unverified |
| particles | large | 0.996 [0.953, 1.005] | passed | 1.007 [0.990, 1.058] | unverified |
| field | large | 1.002 [0.983, 1.006] | passed | 1.054 [1.041, 1.064] | failed |
| graph | large | 1.169 [1.161, 1.183] | failed | 2.503 [2.433, 2.537] | failed |
| contract | large | 0.984 [0.892, 1.022] | passed | 1.005 [0.888, 1.278] | unverified |
| checkpoint | large | 1.000 [0.999, 1.003] | passed | 1.001 [1.000, 1.002] | passed |
| map | large | 1.023 [1.003, 2.718] | unverified | 1.003 [0.165, 1.019] | passed |
| stencil | large | 1.001 [0.993, 1.011] | passed | 1.012 [0.997, 1.197] | unverified |
| convolution | large | 1.014 [0.913, 1.097] | unverified | 0.884 [0.817, 0.943] | passed |
| sum | large | 1.001 [0.998, 1.007] | passed | 1.027 [1.017, 1.033] | unverified |
| densef32 | large | 0.979 [0.854, 1.299] | unverified | 0.871 [0.384, 0.978] | passed |
| batchf64 | large | 1.004 [0.966, 1.047] | passed | 1.014 [0.884, 1.050] | unverified |
| batchmvf64 | large | 1.002 [0.911, 1.007] | passed | 1.004 [0.921, 1.012] | passed |
| family | large | 1.003 [0.940, 1.008] | passed | 0.989 [0.983, 1.077] | unverified |
| add | large | 1.013 [0.997, 3.491] | unverified | 1.020 [0.499, 1.026] | unverified |
| dot | large | 0.988 [0.985, 1.016] | passed | 1.012 [1.007, 1.165] | unverified |
| norm | large | 1.007 [0.995, 1.132] | unverified | 1.026 [0.939, 1.035] | unverified |
| complexf64 | large | 0.976 [0.926, 1.027] | passed | 1.127 [0.926, 1.214] | unverified |
| transpose | large | 0.995 [0.987, 1.020] | passed | 0.987 [0.977, 1.084] | unverified |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 7.481 | 7.375 | 8.288 |
| integrators | 9.119 | 9.040 | 9.538 |
| fields | 181.538 | 179.850 | 194.711 |
| stochastic | 58.269 | 57.090 | 62.227 |
| network | 17.980 | 17.453 | 20.830 |
| discrete | 12.808 | 12.152 | 17.141 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
