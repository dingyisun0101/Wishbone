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
| dense | 242.06 | faer (12) | 259.46 | 0.9329 [0.5065, 0.9776] | passed |
| strided | 242.21 | faer (12) | 266.76 | 0.9080 [0.5037, 0.9691] | passed |
| sparse | 8.9527 | rust-stencil (12) | 14.027 | 0.6383 [0.6128, 0.8417] | passed |
| particles | 112.97 | rust (1) | 235.66 | 0.4794 [0.4784, 0.9652] | passed |
| field | 11.903 | rust (12) | 15.102 | 0.7882 [0.7712, 1.3515] | unverified |
| graph | 0.28037 | rust (1) | 19.485 | 0.0144 [0.0112, 0.0147] | passed |
| contract | 29.127 | faer (12) | 51.205 | 0.5688 [0.5232, 0.6570] | passed |
| checkpoint | 1687.8 | rust (1) | 1747.5 | 0.9658 [0.9657, 0.9729] | passed |
| map | 3.4024 | rust (12) | 9.4159 | 0.3613 [0.3084, 0.5426] | passed |
| stencil | 4.7129 | rust (12) | 15.18 | 0.3105 [0.3105, 0.6439] | passed |
| convolution | 4.7588 | rust (12) | 14.056 | 0.3386 [0.3323, 0.4114] | passed |
| sum | 14.86 | ndarray (1) | 132.88 | 0.1118 [0.1026, 0.1296] | passed |
| densef32 | 67.106 | cublas-pinned (1) | 65.829 | 1.0194 [0.6647, 1.0284] | passed |
| batchf64 | 143.58 | faer (12) | 200.56 | 0.7159 [0.6851, 0.7218] | passed |
| batchmvf64 | 31.015 | cublas-pinned (1) | 30.351 | 1.0219 [0.8504, 1.0839] | passed |
| family | 142.77 | rust (1) | 342.69 | 0.4166 [0.4055, 0.5039] | passed |
| add | 15.837 | ndarray (1) | 128.25 | 0.1235 [0.1028, 0.1240] | passed |
| dot | 17.413 | cublas-pinned (1) | 20.002 | 0.8706 [0.8233, 0.9436] | passed |
| norm | 28.239 | cublas-pinned (1) | 121.58 | 0.2323 [0.2286, 0.2597] | passed |
| complexf64 | 698.64 | faer (12) | 841.03 | 0.8307 [0.7887, 0.8994] | passed |
| transpose | 158.6 | ndarray (1) | 654.24 | 0.2424 [0.2339, 0.2654] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 15 | 31 | 17 |
| Dispatch | 1.05 | 25 | 13 | 25 |
| Collection | 1.02 | 7 | 25 | 31 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 17 | 31 | 15 |
| Dispatch | 1.05 | 25 | 13 | 25 |
| Collection | 1.02 | 12 | 27 | 24 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.491 | faer (12) | 0.0713 | 6.886 [6.793, 6.939] | failed | faer (12) | 0.0713 | 6.886 [6.793, 6.939] |
| strided | small | 0.8499 | ndarray (1) | 0.09269 | 9.170 [9.157, 9.187] | failed | ndarray (1) | 0.09269 | 9.170 [9.157, 9.187] |
| sparse | small | 1.072 | rust-stencil (12) | 0.04428 | 24.216 [23.882, 26.963] | failed | rust-stencil (12) | 0.04428 | 24.216 [23.882, 26.963] |
| particles | small | 1.007 | rust (1) | 0.007048 | 142.921 [138.190, 144.114] | failed | rust (1) | 0.007048 | 142.921 [138.190, 144.114] |
| field | small | 1.051 | rust (1) | 0.007071 | 148.561 [146.178, 149.432] | failed | rust (1) | 0.007071 | 148.561 [146.178, 149.432] |
| graph | small | 0.4746 | rust (1) | 0.01659 | 28.611 [28.269, 31.400] | failed | rust (1) | 0.01659 | 28.611 [28.269, 31.400] |
| contract | small | 0.6189 | rust (1) | 0.02647 | 23.383 [19.405, 23.477] | failed | rust (1) | 0.02647 | 23.383 [19.405, 23.477] |
| checkpoint | small | 4.304 | rust (1) | 2.605 | 1.652 [1.637, 2.535] | failed | rust (1) | 2.605 | 1.652 [1.637, 2.535] |
| map | small | 0.1373 | ndarray (1) | 0.002983 | 46.033 [45.870, 54.929] | failed | ndarray (1) | 0.002983 | 46.033 [45.870, 54.929] |
| stencil | small | 0.3231 | rust (1) | 0.007064 | 45.736 [44.876, 54.745] | failed | rust (1) | 0.007064 | 45.736 [44.876, 54.745] |
| convolution | small | 0.313 | rust (1) | 0.006488 | 48.250 [40.765, 71.603] | failed | rust (1) | 0.006488 | 48.250 [40.765, 71.603] |
| sum | small | 0.162 | rust (1) | 0.002746 | 58.989 [57.289, 112.158] | failed | rust (1) | 0.002746 | 58.989 [57.289, 112.158] |
| densef32 | small | 0.4901 | faer (12) | 0.04214 | 11.630 [11.229, 11.902] | failed | faer (12) | 0.04214 | 11.630 [11.229, 11.902] |
| batchf64 | small | 0.6458 | rust (1) | 0.1304 | 4.954 [2.758, 4.988] | failed | rust (1) | 0.1304 | 4.954 [2.758, 4.988] |
| batchmvf64 | small | 0.5204 | rust (1) | 0.06094 | 8.540 [8.432, 8.816] | failed | rust (1) | 0.06094 | 8.540 [8.432, 8.816] |
| family | small | 0.3912 | rust (1) | 0.03146 | 12.436 [12.186, 24.635] | failed | rust (1) | 0.03146 | 12.436 [12.186, 24.635] |
| add | small | 0.151 | rust (1) | 0.002772 | 54.479 [51.562, 67.882] | failed | rust (1) | 0.002772 | 54.479 [51.562, 67.882] |
| dot | small | 0.1379 | ndarray (1) | 0.004131 | 33.377 [28.032, 34.993] | failed | ndarray (1) | 0.004131 | 33.377 [28.032, 34.993] |
| norm | small | 0.3621 | ndarray (1) | 0.003886 | 93.169 [53.118, 138.204] | failed | ndarray (1) | 0.003886 | 93.169 [53.118, 138.204] |
| complexf64 | small | 0.5472 | faer (12) | 0.08142 | 6.721 [6.654, 11.683] | failed | faer (12) | 0.08142 | 6.721 [6.654, 11.683] |
| transpose | small | 0.5106 | transpose (1) | 0.02774 | 18.408 [15.664, 18.542] | failed | transpose (1) | 0.02774 | 18.408 [15.664, 18.542] |
| dense | medium | 156.4 | faer (12) | 23.01 | 6.796 [1.206, 51.989] | failed | faer (12) | 23.01 | 6.796 [1.134, 45.340] |
| strided | medium | 126 | gpu (1) | 27.3 | 4.618 [1.123, 53.843] | failed | faer (12) | 28.99 | 4.348 [1.069, 43.243] |
| sparse | medium | 2.507 | fixed (12) | 2.343 | 1.070 [1.066, 1.074] | passed | rust-stencil (12) | 5.072 | 0.494 [0.483, 0.535] |
| particles | medium | 22.41 | rust (1) | 12.96 | 1.729 [1.648, 8.333] | failed | rust (1) | 12.96 | 1.729 [1.648, 8.333] |
| field | medium | 4.014 | ndarray (1) | 1.341 | 2.993 [2.945, 3.022] | failed | ndarray (1) | 1.341 | 2.993 [2.945, 3.022] |
| graph | medium | 0.4362 | fixed (12) | 0.1761 | 2.477 [2.248, 2.650] | failed | rust (1) | 1.193 | 0.366 [0.360, 0.388] |
| contract | medium | 8.248 | faer (12) | 6.581 | 1.253 [1.194, 1.259] | failed | faer (12) | 6.581 | 1.253 [1.194, 1.259] |
| checkpoint | medium | 56.77 | rust (1) | 55.09 | 1.031 [1.029, 1.033] | passed | rust (1) | 55.09 | 1.031 [1.029, 1.033] |
| map | medium | 0.8902 | ndarray (1) | 0.7373 | 1.207 [1.202, 1.235] | failed | ndarray (1) | 0.7373 | 1.207 [1.202, 1.235] |
| stencil | medium | 1.486 | ndarray (1) | 1.353 | 1.098 [1.087, 1.119] | unverified | ndarray (1) | 1.353 | 1.098 [1.087, 1.119] |
| convolution | medium | 1.67 | ndarray (1) | 1.391 | 1.200 [1.077, 1.318] | unverified | ndarray (1) | 1.391 | 1.200 [1.077, 1.298] |
| sum | medium | 4.615 | ndarray (1) | 4.325 | 1.067 [1.026, 1.092] | passed | ndarray (1) | 4.325 | 1.067 [0.921, 1.092] |
| densef32 | medium | 20.85 | cublas-pinned (1) | 19.64 | 1.062 [1.025, 1.068] | passed | cublas-pinned (1) | 19.64 | 1.062 [0.765, 1.068] |
| batchf64 | medium | 40.71 | fixed (12) | 41.7 | 0.976 [0.833, 1.467] | unverified | faer (12) | 174.3 | 0.233 [0.216, 0.312] |
| batchmvf64 | medium | 33 | fixed (12) | 32.94 | 1.002 [0.517, 1.019] | passed | cublas-pinned (1) | 100.8 | 0.327 [0.285, 0.382] |
| family | medium | 20.32 | rust (1) | 16.48 | 1.233 [0.986, 1.393] | unverified | rust (1) | 16.48 | 1.233 [0.937, 1.293] |
| add | medium | 3.108 | fixed (12) | 2.542 | 1.223 [0.664, 2.807] | unverified | rust (1) | 4.533 | 0.686 [0.504, 1.742] |
| dot | medium | 8.174 | fixed (12) | 8.172 | 1.000 [0.981, 1.263] | unverified | ndarray (1) | 8.76 | 0.933 [0.731, 1.040] |
| norm | medium | 8.627 | ndarray (1) | 6.235 | 1.384 [0.979, 2.580] | unverified | ndarray (1) | 6.235 | 1.384 [0.724, 2.580] |
| complexf64 | medium | 158.8 | faer (12) | 50.87 | 3.122 [1.107, 32.512] | failed | faer (12) | 50.87 | 3.122 [1.107, 32.512] |
| transpose | medium | 5.284 | ndarray (1) | 4.736 | 1.116 [1.108, 1.128] | failed | ndarray (1) | 4.736 | 1.116 [1.108, 1.128] |
| dense | large | 235.5 | gpu (1) | 234 | 1.006 [0.971, 1.057] | passed | faer (12) | 259.5 | 0.908 [0.501, 0.968] |
| strided | large | 237.7 | gpu (1) | 232.1 | 1.024 [1.001, 1.028] | passed | faer (12) | 266.8 | 0.891 [0.502, 0.917] |
| sparse | large | 9.036 | fixed (12) | 8.899 | 1.015 [1.005, 5.996] | unverified | rust-stencil (12) | 14.03 | 0.644 [0.638, 4.207] |
| particles | large | 114.8 | fixed (12) | 111.6 | 1.029 [0.942, 1.203] | unverified | rust (1) | 235.7 | 0.487 [0.485, 0.851] |
| field | large | 12.42 | fixed (12) | 12.04 | 1.032 [0.805, 1.117] | unverified | rust (12) | 15.1 | 0.823 [0.802, 0.894] |
| graph | large | 0.4515 | fixed (12) | 0.1776 | 2.542 [2.439, 2.649] | failed | rust (1) | 19.49 | 0.023 [0.017, 0.024] |
| contract | large | 28.89 | fixed (12) | 28.47 | 1.015 [0.996, 1.121] | unverified | faer (12) | 51.21 | 0.564 [0.511, 0.718] |
| checkpoint | large | 1690 | fixed (12) | 1688 | 1.001 [0.995, 1.022] | passed | rust (1) | 1747 | 0.967 [0.966, 1.006] |
| map | large | 3.343 | fixed (12) | 3.333 | 1.003 [0.996, 1.761] | unverified | rust (12) | 9.416 | 0.355 [0.315, 0.550] |
| stencil | large | 4.585 | fixed (12) | 4.979 | 0.921 [0.861, 1.443] | unverified | rust (12) | 15.18 | 0.302 [0.266, 0.512] |
| convolution | large | 4.572 | fixed (12) | 5.279 | 0.866 [0.848, 1.074] | passed | rust (12) | 14.06 | 0.325 [0.283, 0.340] |
| sum | large | 14.92 | gpu (1) | 14.59 | 1.023 [1.008, 1.224] | unverified | ndarray (1) | 132.9 | 0.112 [0.103, 0.130] |
| densef32 | large | 67.25 | cublas-pinned (1) | 65.83 | 1.022 [1.007, 1.033] | passed | cublas-pinned (1) | 65.83 | 1.022 [0.678, 1.033] |
| batchf64 | large | 144.7 | fixed (12) | 141.2 | 1.025 [0.988, 1.092] | passed | faer (12) | 200.6 | 0.722 [0.691, 0.739] |
| batchmvf64 | large | 31.02 | cublas-pinned (1) | 30.35 | 1.022 [1.004, 1.689] | unverified | cublas-pinned (1) | 30.35 | 1.022 [0.848, 1.646] |
| family | large | 141.8 | fixed (12) | 143.7 | 0.987 [0.981, 1.011] | passed | rust (1) | 342.7 | 0.414 [0.405, 0.433] |
| add | large | 15.9 | fixed (12) | 16.28 | 0.977 [0.707, 1.031] | passed | ndarray (1) | 128.3 | 0.124 [0.110, 0.124] |
| dot | large | 19.09 | gpu (1) | 17.46 | 1.093 [1.007, 1.101] | unverified | cublas-pinned (1) | 20 | 0.955 [0.880, 0.993] |
| norm | large | 28.37 | gpu (1) | 28.45 | 0.997 [0.955, 1.095] | passed | cublas-pinned (1) | 121.6 | 0.233 [0.230, 0.258] |
| complexf64 | large | 699.1 | gpu (1) | 698.2 | 1.001 [1.000, 1.014] | passed | faer (12) | 841 | 0.831 [0.789, 0.896] |
| transpose | large | 162.3 | fixed (12) | 155 | 1.047 [0.981, 1.131] | unverified | ndarray (1) | 654.2 | 0.248 [0.233, 0.257] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.048 [1.037, 1.062] | unverified | 1.227 [1.209, 1.435] | failed |
| strided | small | 1.040 [1.034, 1.060] | unverified | 1.108 [1.097, 1.147] | failed |
| sparse | small | 1.055 [1.046, 1.100] | unverified | 1.171 [1.139, 1.187] | failed |
| particles | small | 1.102 [1.073, 1.429] | failed | 1.250 [0.983, 1.279] | unverified |
| field | small | 1.074 [1.067, 1.093] | failed | 1.459 [1.447, 1.467] | failed |
| graph | small | 1.150 [1.140, 1.238] | failed | 2.299 [1.762, 2.834] | failed |
| contract | small | 1.035 [1.027, 1.038] | passed | 1.150 [1.147, 1.175] | failed |
| checkpoint | small | 1.014 [0.954, 1.018] | passed | 1.108 [1.099, 1.114] | failed |
| map | small | 1.157 [1.144, 1.210] | failed | 1.149 [1.105, 1.353] | failed |
| stencil | small | 1.080 [1.065, 1.112] | failed | 1.343 [1.298, 1.642] | failed |
| convolution | small | 1.139 [1.068, 1.156] | failed | 1.849 [1.301, 2.467] | failed |
| sum | small | 1.188 [1.095, 1.250] | failed | 1.869 [1.801, 2.685] | failed |
| densef32 | small | 1.073 [1.063, 1.083] | failed | 1.190 [1.173, 1.217] | failed |
| batchf64 | small | 1.044 [1.030, 1.056] | unverified | 1.201 [1.194, 1.212] | failed |
| batchmvf64 | small | 1.060 [1.044, 1.082] | unverified | 1.216 [1.194, 1.238] | failed |
| family | small | 1.057 [1.029, 1.112] | unverified | 1.226 [1.214, 1.257] | failed |
| add | small | 1.324 [1.318, 1.336] | failed | 1.691 [1.654, 2.822] | failed |
| dot | small | 1.274 [1.221, 1.313] | failed | 1.992 [1.985, 2.009] | failed |
| norm | small | 1.061 [1.060, 1.062] | failed | 1.258 [1.256, 1.261] | failed |
| complexf64 | small | 1.040 [1.028, 1.055] | unverified | 1.174 [1.167, 1.180] | failed |
| transpose | small | 1.038 [1.028, 1.066] | unverified | 1.184 [1.177, 1.194] | failed |
| dense | medium | 1.277 [0.459, 2.966] | unverified | 0.941 [0.102, 1.298] | unverified |
| strided | medium | 1.373 [0.117, 10.742] | unverified | 0.646 [0.224, 1.175] | unverified |
| sparse | medium | 1.025 [1.019, 1.031] | passed | 1.090 [1.078, 1.092] | failed |
| particles | medium | 0.987 [0.210, 2.172] | unverified | 1.111 [0.474, 1.197] | unverified |
| field | medium | 1.014 [1.010, 1.017] | passed | 1.101 [1.097, 1.106] | failed |
| graph | medium | 1.185 [1.144, 1.266] | failed | 2.465 [2.255, 2.504] | failed |
| contract | medium | 1.004 [0.999, 1.009] | passed | 1.010 [1.007, 1.013] | passed |
| checkpoint | medium | 1.003 [1.001, 1.007] | passed | 1.008 [1.006, 1.011] | passed |
| map | medium | 1.030 [1.028, 1.038] | passed | 1.022 [1.005, 1.029] | unverified |
| stencil | medium | 1.019 [1.004, 1.059] | unverified | 1.041 [0.891, 1.064] | unverified |
| convolution | medium | 1.016 [1.007, 1.019] | passed | 1.076 [1.060, 1.095] | failed |
| sum | medium | 1.018 [1.002, 1.041] | passed | 1.009 [0.983, 1.132] | unverified |
| densef32 | medium | 1.021 [0.163, 16.456] | unverified | 2.611 [0.172, 21.290] | unverified |
| batchf64 | medium | 1.038 [0.791, 1.038] | passed | 1.020 [0.852, 1.037] | unverified |
| batchmvf64 | medium | 0.977 [0.943, 1.990] | unverified | 0.938 [0.375, 1.147] | unverified |
| family | medium | 1.000 [0.981, 1.032] | passed | 1.020 [1.003, 1.056] | unverified |
| add | medium | 0.941 [0.769, 16.502] | unverified | 1.155 [0.067, 1.979] | unverified |
| dot | medium | 1.004 [0.995, 1.027] | passed | 1.001 [0.992, 1.025] | unverified |
| norm | medium | 0.701 [0.507, 1.006] | passed | 1.132 [0.789, 1.514] | unverified |
| complexf64 | medium | 1.105 [0.260, 20.590] | unverified | 1.977 [0.597, 13.362] | unverified |
| transpose | medium | 1.000 [0.902, 1.051] | unverified | 1.007 [0.959, 1.011] | passed |
| dense | large | 0.456 [0.409, 1.010] | passed | 0.762 [0.300, 1.057] | unverified |
| strided | large | 1.069 [0.816, 3.438] | unverified | 2.407 [0.920, 2.407] | unverified |
| sparse | large | 1.014 [0.593, 1.019] | passed | 1.012 [0.928, 1.034] | unverified |
| particles | large | 1.010 [0.895, 1.362] | unverified | 1.005 [0.960, 1.227] | unverified |
| field | large | 1.005 [0.647, 1.022] | passed | 1.042 [0.979, 1.300] | unverified |
| graph | large | 1.188 [1.137, 1.189] | failed | 2.562 [2.458, 2.613] | failed |
| contract | large | 1.009 [0.995, 1.049] | passed | 1.080 [0.985, 1.142] | unverified |
| checkpoint | large | 1.000 [0.981, 1.010] | passed | 0.999 [0.978, 1.002] | passed |
| map | large | 0.844 [0.515, 1.018] | passed | 1.009 [0.982, 1.749] | unverified |
| stencil | large | 0.906 [0.458, 1.012] | passed | 1.031 [0.900, 1.432] | unverified |
| convolution | large | 1.079 [0.934, 1.107] | unverified | 0.892 [0.869, 1.206] | unverified |
| sum | large | 0.997 [0.997, 1.077] | unverified | 1.046 [0.998, 1.084] | unverified |
| densef32 | large | 0.557 [0.158, 1.090] | unverified | 1.171 [0.706, 4.567] | unverified |
| batchf64 | large | 1.004 [0.992, 1.171] | unverified | 1.008 [0.972, 1.151] | unverified |
| batchmvf64 | large | 0.993 [0.975, 1.010] | passed | 1.016 [0.993, 1.052] | unverified |
| family | large | 0.980 [0.941, 1.006] | passed | 1.011 [0.995, 1.066] | unverified |
| add | large | 1.026 [0.992, 1.403] | unverified | 0.980 [0.702, 1.011] | passed |
| dot | large | 1.022 [0.986, 1.488] | unverified | 0.998 [0.559, 1.016] | passed |
| norm | large | 1.000 [0.926, 1.041] | passed | 0.995 [0.866, 1.031] | unverified |
| complexf64 | large | 0.690 [0.655, 1.043] | passed | 0.903 [0.472, 1.033] | unverified |
| transpose | large | 1.000 [0.988, 1.039] | passed | 0.976 [0.931, 0.992] | passed |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 7.174 | 7.001 | 8.186 |
| integrators | 8.995 | 8.909 | 9.621 |
| fields | 180.304 | 179.040 | 194.976 |
| stochastic | 57.678 | 56.096 | 69.533 |
| network | 17.831 | 16.962 | 22.485 |
| discrete | 12.290 | 11.864 | 17.865 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
