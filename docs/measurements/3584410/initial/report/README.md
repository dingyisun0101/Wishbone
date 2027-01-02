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

**Timing outcome — unverified.** 17 passed, 0 failed and 4 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 246.02 | faer (12) | 271.53 | 0.9061 [0.6609, 1.0609] | passed |
| strided | 255.62 | faer (12) | 250.04 | 1.0223 [0.9113, 1.0954] | passed |
| sparse | 9.6581 | rust-stencil (12) | 13.742 | 0.7028 [0.5886, 1.2248] | unverified |
| particles | 140.89 | rust (1) | 238.03 | 0.5919 [0.3823, 0.7432] | passed |
| field | 12.112 | rust (12) | 14.989 | 0.8081 [0.7139, 1.2469] | unverified |
| graph | 0.29294 | rust (1) | 19.169 | 0.0153 [0.0146, 0.0156] | passed |
| contract | 28.948 | faer (12) | 50.781 | 0.5701 [0.5316, 0.6297] | passed |
| checkpoint | 1694.9 | rust (1) | 1755.2 | 0.9657 [0.9625, 0.9713] | passed |
| map | 3.1766 | rust (12) | 9.3504 | 0.3397 [0.3303, 0.5333] | passed |
| stencil | 4.2562 | rust (12) | 15.056 | 0.2827 [0.2641, 0.4809] | passed |
| convolution | 6.2789 | rust (12) | 14.331 | 0.4381 [0.2856, 0.4803] | passed |
| sum | 21.348 | ndarray (1) | 139.41 | 0.1531 [0.1083, 0.2299] | passed |
| densef32 | 66.829 | cublas-pinned (1) | 65.961 | 1.0132 [0.9597, 1.0446] | passed |
| batchf64 | 206.74 | faer (12) | 201.72 | 1.0249 [0.9757, 1.0470] | passed |
| batchmvf64 | 34.913 | cublas-pinned (1) | 33.208 | 1.0514 [1.0089, 1.1249] | unverified |
| family | 159.29 | rust (1) | 361.35 | 0.4408 [0.3975, 0.4568] | passed |
| add | 23.349 | ndarray (1) | 144.19 | 0.1619 [0.0893, 0.2437] | passed |
| dot | 19.808 | cublas-pinned (1) | 21.73 | 0.9116 [0.8366, 1.4663] | unverified |
| norm | 31.472 | cublas-reuse (1) | 131.15 | 0.2400 [0.2280, 0.2568] | passed |
| complexf64 | 727.79 | cublas-pinned (1) | 885.39 | 0.8220 [0.8091, 0.8573] | passed |
| transpose | 153.99 | ndarray (1) | 652.14 | 0.2361 [0.2235, 0.2392] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 14 | 31 | 18 |
| Dispatch | 1.05 | 31 | 11 | 21 |
| Collection | 1.02 | 3 | 31 | 29 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 16 | 30 | 17 |
| Dispatch | 1.05 | 31 | 11 | 21 |
| Collection | 1.02 | 9 | 26 | 28 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4883 | faer (12) | 0.07144 | 6.835 [6.705, 6.877] | failed | faer (12) | 0.07144 | 6.835 [6.705, 6.877] |
| strided | small | 0.8529 | ndarray (1) | 0.09313 | 9.159 [8.986, 9.264] | failed | ndarray (1) | 0.09313 | 9.159 [8.986, 9.264] |
| sparse | small | 1.074 | rust-stencil (12) | 0.04714 | 22.771 [21.572, 23.463] | failed | rust-stencil (12) | 0.04714 | 22.771 [21.572, 23.463] |
| particles | small | 0.9936 | rust (1) | 0.006913 | 143.733 [141.726, 170.082] | failed | rust (1) | 0.006913 | 143.733 [141.726, 170.082] |
| field | small | 1.048 | rust (1) | 0.006162 | 170.054 [169.534, 175.341] | failed | rust (1) | 0.006162 | 170.054 [169.534, 175.341] |
| graph | small | 0.4642 | rust (1) | 0.01709 | 27.166 [25.912, 27.856] | failed | rust (1) | 0.01709 | 27.166 [25.912, 27.856] |
| contract | small | 0.6162 | rust (1) | 0.02215 | 27.821 [26.528, 29.550] | failed | rust (1) | 0.02215 | 27.821 [26.528, 29.550] |
| checkpoint | small | 4.377 | rust (1) | 2.606 | 1.680 [1.674, 1.688] | failed | rust (1) | 2.606 | 1.680 [1.674, 1.688] |
| map | small | 0.1355 | ndarray (1) | 0.002988 | 45.349 [45.151, 54.181] | failed | ndarray (1) | 0.002988 | 45.349 [45.151, 54.181] |
| stencil | small | 0.3389 | rust (1) | 0.006112 | 55.447 [53.924, 92.322] | failed | rust (1) | 0.006112 | 55.447 [53.924, 92.322] |
| convolution | small | 0.3071 | rust (1) | 0.007756 | 39.600 [28.275, 40.736] | failed | rust (1) | 0.007756 | 39.600 [28.275, 40.736] |
| sum | small | 0.1644 | rust (1) | 0.002521 | 65.211 [50.812, 66.325] | failed | rust (1) | 0.002521 | 65.211 [50.812, 66.325] |
| densef32 | small | 0.4928 | faer (12) | 0.04017 | 12.266 [12.095, 12.479] | failed | faer (12) | 0.04017 | 12.266 [12.095, 12.479] |
| batchf64 | small | 0.656 | rust (1) | 0.1874 | 3.500 [3.493, 3.585] | failed | rust (1) | 0.1874 | 3.500 [3.493, 3.585] |
| batchmvf64 | small | 0.5284 | rust (1) | 0.05578 | 9.472 [9.020, 9.568] | failed | rust (1) | 0.05578 | 9.472 [9.020, 9.568] |
| family | small | 0.3655 | rust (1) | 0.03149 | 11.606 [8.486, 14.015] | failed | rust (1) | 0.03149 | 11.606 [8.486, 14.015] |
| add | small | 0.15 | rust (1) | 0.002668 | 56.234 [48.401, 61.831] | failed | rust (1) | 0.002668 | 56.234 [48.401, 61.831] |
| dot | small | 0.1332 | rust (1) | 0.004444 | 29.975 [28.737, 32.950] | failed | rust (1) | 0.004444 | 29.975 [28.737, 32.950] |
| norm | small | 0.3645 | rust (1) | 0.003361 | 108.445 [90.102, 109.036] | failed | rust (1) | 0.003361 | 108.445 [90.102, 109.036] |
| complexf64 | small | 0.5349 | faer (12) | 0.08124 | 6.584 [6.523, 6.661] | failed | faer (12) | 0.08124 | 6.584 [6.523, 6.661] |
| transpose | small | 0.5075 | transpose (1) | 0.02756 | 18.414 [15.428, 18.521] | failed | transpose (1) | 0.02756 | 18.414 [15.428, 18.521] |
| dense | medium | 25.12 | faer (12) | 21.71 | 1.157 [1.131, 1.213] | failed | faer (12) | 21.71 | 1.157 [1.131, 1.213] |
| strided | medium | 30.16 | faer (12) | 27.57 | 1.094 [1.073, 1.213] | unverified | faer (12) | 27.57 | 1.094 [1.073, 1.213] |
| sparse | medium | 2.485 | fixed (12) | 2.33 | 1.067 [1.061, 1.081] | passed | rust-stencil (12) | 5.094 | 0.488 [0.483, 0.494] |
| particles | medium | 18.67 | rust (1) | 12.9 | 1.447 [1.415, 1.472] | failed | rust (1) | 12.9 | 1.447 [1.415, 1.472] |
| field | medium | 4.048 | ndarray (1) | 1.335 | 3.031 [3.007, 3.042] | failed | ndarray (1) | 1.335 | 3.031 [3.007, 3.042] |
| graph | medium | 0.4543 | fixed (12) | 0.1838 | 2.471 [2.415, 2.494] | failed | rust (1) | 1.197 | 0.380 [0.372, 0.383] |
| contract | medium | 8.287 | faer (12) | 6.576 | 1.260 [1.252, 1.316] | failed | faer (12) | 6.576 | 1.260 [1.252, 1.316] |
| checkpoint | medium | 56.78 | rust (1) | 55.1 | 1.030 [1.030, 1.033] | passed | rust (1) | 55.1 | 1.030 [1.030, 1.033] |
| map | medium | 0.897 | rust (1) | 0.7336 | 1.223 [1.213, 1.315] | failed | rust (1) | 0.7336 | 1.223 [1.213, 1.315] |
| stencil | medium | 1.493 | ndarray (1) | 1.338 | 1.116 [1.070, 1.126] | unverified | ndarray (1) | 1.338 | 1.116 [1.070, 1.126] |
| convolution | medium | 1.503 | fixed (12) | 1.422 | 1.057 [1.045, 1.067] | passed | ndarray (1) | 1.425 | 1.055 [0.872, 1.060] |
| sum | medium | 4.588 | ndarray (1) | 4.28 | 1.072 [1.060, 1.128] | unverified | ndarray (1) | 4.28 | 1.072 [1.060, 1.128] |
| densef32 | medium | 19.27 | cublas-pinned (1) | 18.05 | 1.068 [1.053, 1.140] | unverified | cublas-pinned (1) | 18.05 | 1.068 [1.053, 1.140] |
| batchf64 | medium | 37.3 | fixed (12) | 37.44 | 0.996 [0.926, 1.024] | passed | faer (12) | 159.3 | 0.234 [0.229, 0.239] |
| batchmvf64 | medium | 30.29 | fixed (12) | 29.72 | 1.019 [1.007, 1.086] | passed | cublas-pinned (1) | 102.6 | 0.295 [0.291, 0.308] |
| family | medium | 19.41 | rust (1) | 16.35 | 1.187 [1.128, 1.199] | failed | rust (1) | 16.35 | 1.187 [1.128, 1.199] |
| add | medium | 2.308 | fixed (12) | 2.073 | 1.114 [0.529, 1.158] | unverified | ndarray (1) | 4.38 | 0.527 [0.516, 0.545] |
| dot | medium | 8.059 | ndarray (1) | 7.829 | 1.029 [1.019, 1.065] | passed | ndarray (1) | 7.829 | 1.029 [1.019, 1.065] |
| norm | medium | 8.639 | ndarray (1) | 6.032 | 1.432 [1.424, 1.439] | failed | ndarray (1) | 6.032 | 1.432 [1.424, 1.439] |
| complexf64 | medium | 77.04 | faer (12) | 51.04 | 1.509 [1.102, 2.880] | failed | faer (12) | 51.04 | 1.509 [1.102, 2.880] |
| transpose | medium | 5.262 | ndarray (1) | 4.734 | 1.112 [1.097, 1.125] | unverified | ndarray (1) | 4.734 | 1.112 [1.097, 1.125] |
| dense | large | 237.3 | gpu (1) | 236.7 | 1.003 [0.960, 1.009] | passed | faer (12) | 271.5 | 0.874 [0.638, 1.004] |
| strided | large | 240.8 | gpu (1) | 236.3 | 1.019 [0.983, 1.043] | passed | faer (12) | 250 | 0.963 [0.914, 0.982] |
| sparse | large | 13.74 | fixed (12) | 7.915 | 1.736 [0.959, 5.318] | unverified | rust-stencil (12) | 13.74 | 1.000 [0.676, 3.071] |
| particles | large | 120 | fixed (12) | 122.1 | 0.982 [0.768, 1.239] | unverified | rust (1) | 238 | 0.504 [0.383, 0.701] |
| field | large | 20.87 | rust (12) | 14.99 | 1.393 [0.804, 3.946] | unverified | rust (12) | 14.99 | 1.393 [0.778, 3.946] |
| graph | large | 0.4645 | fixed (12) | 0.1851 | 2.510 [2.413, 2.550] | failed | rust (1) | 19.17 | 0.024 [0.024, 0.025] |
| contract | large | 29.76 | fixed (12) | 26.57 | 1.120 [0.985, 1.139] | unverified | faer (12) | 50.78 | 0.586 [0.515, 0.623] |
| checkpoint | large | 1693 | fixed (12) | 1705 | 0.993 [0.983, 1.000] | passed | rust (1) | 1755 | 0.964 [0.961, 0.971] |
| map | large | 3.417 | fixed (12) | 3.096 | 1.103 [0.345, 1.768] | unverified | rust (12) | 9.35 | 0.365 [0.321, 0.576] |
| stencil | large | 4.274 | fixed (12) | 4.624 | 0.924 [0.851, 1.063] | passed | rust (12) | 15.06 | 0.284 [0.266, 0.304] |
| convolution | large | 4.966 | fixed (12) | 6.098 | 0.814 [0.769, 1.162] | unverified | rust (12) | 14.33 | 0.347 [0.285, 0.477] |
| sum | large | 18.17 | gpu (1) | 16.71 | 1.087 [0.946, 1.477] | unverified | ndarray (1) | 139.4 | 0.130 [0.112, 0.154] |
| densef32 | large | 67.06 | cublas-pinned (1) | 65.96 | 1.017 [1.009, 1.059] | passed | cublas-pinned (1) | 65.96 | 1.017 [0.963, 1.059] |
| batchf64 | large | 217.3 | faer (12) | 201.7 | 1.077 [1.019, 1.155] | unverified | faer (12) | 201.7 | 1.077 [1.003, 1.152] |
| batchmvf64 | large | 34.6 | cublas-pinned (1) | 33.21 | 1.042 [1.006, 1.317] | unverified | cublas-pinned (1) | 33.21 | 1.042 [1.002, 1.317] |
| family | large | 156.3 | fixed (12) | 152.7 | 1.023 [0.992, 1.097] | passed | rust (1) | 361.3 | 0.433 [0.403, 0.476] |
| add | large | 16 | fixed (12) | 28.01 | 0.571 [0.490, 2.038] | unverified | ndarray (1) | 144.2 | 0.111 [0.091, 0.462] |
| dot | large | 18.55 | gpu (1) | 18.58 | 0.998 [0.928, 1.338] | unverified | cublas-pinned (1) | 21.73 | 0.854 [0.806, 1.062] |
| norm | large | 29.89 | gpu (1) | 29.24 | 1.022 [1.005, 1.103] | unverified | cublas-reuse (1) | 131.1 | 0.228 [0.221, 0.256] |
| complexf64 | large | 715.3 | gpu (1) | 716.9 | 0.998 [0.957, 1.004] | passed | cublas-pinned (1) | 885.4 | 0.808 [0.806, 0.854] |
| transpose | large | 152.5 | fixed (12) | 155.5 | 0.981 [0.933, 1.042] | passed | ndarray (1) | 652.1 | 0.234 [0.223, 0.237] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.038 [1.024, 1.056] | unverified | 1.219 [1.197, 1.237] | failed |
| strided | small | 1.037 [1.021, 1.050] | passed | 1.107 [1.090, 1.124] | failed |
| sparse | small | 1.043 [1.034, 1.047] | passed | 1.150 [1.133, 1.194] | failed |
| particles | small | 1.104 [1.052, 1.130] | failed | 1.263 [1.226, 1.304] | failed |
| field | small | 1.086 [1.083, 1.092] | failed | 1.461 [1.449, 1.490] | failed |
| graph | small | 1.154 [1.145, 1.162] | failed | 2.343 [2.336, 2.351] | failed |
| contract | small | 1.029 [1.017, 1.040] | passed | 1.174 [1.155, 1.185] | failed |
| checkpoint | small | 1.014 [1.003, 1.029] | passed | 1.108 [1.088, 1.245] | failed |
| map | small | 1.140 [1.126, 1.144] | failed | 1.156 [1.103, 1.233] | failed |
| stencil | small | 1.114 [1.102, 1.131] | failed | 1.277 [1.256, 1.328] | failed |
| convolution | small | 1.068 [1.061, 1.087] | failed | 1.348 [1.323, 1.367] | failed |
| sum | small | 1.222 [1.214, 1.227] | failed | 1.794 [1.783, 1.809] | failed |
| densef32 | small | 1.054 [1.040, 1.089] | unverified | 1.194 [1.179, 1.217] | failed |
| batchf64 | small | 1.024 [1.004, 1.047] | passed | 1.228 [1.209, 1.241] | failed |
| batchmvf64 | small | 1.051 [1.041, 1.057] | unverified | 1.240 [1.229, 1.260] | failed |
| family | small | 1.076 [1.032, 1.090] | unverified | 1.249 [1.217, 1.289] | failed |
| add | small | 1.207 [0.999, 1.321] | unverified | 1.714 [1.705, 1.781] | failed |
| dot | small | 1.412 [1.341, 1.480] | failed | 2.027 [1.928, 2.078] | failed |
| norm | small | 0.966 [0.891, 1.057] | unverified | 1.265 [1.105, 1.592] | failed |
| complexf64 | small | 1.040 [1.026, 1.061] | unverified | 1.176 [1.167, 1.191] | failed |
| transpose | small | 1.075 [1.056, 1.110] | failed | 1.172 [1.144, 1.205] | failed |
| dense | medium | 0.995 [0.974, 1.013] | passed | 1.017 [0.970, 1.040] | unverified |
| strided | medium | 0.979 [0.957, 1.004] | passed | 1.027 [1.004, 1.042] | unverified |
| sparse | medium | 1.029 [1.022, 1.032] | passed | 1.076 [1.074, 1.080] | failed |
| particles | medium | 1.002 [0.996, 1.014] | passed | 1.056 [1.028, 1.066] | failed |
| field | medium | 1.016 [1.006, 1.019] | passed | 1.112 [1.102, 1.300] | failed |
| graph | medium | 1.166 [1.162, 1.169] | failed | 2.475 [2.415, 2.517] | failed |
| contract | medium | 1.004 [0.995, 1.007] | passed | 1.010 [1.008, 1.014] | passed |
| checkpoint | medium | 1.002 [1.001, 1.002] | passed | 1.013 [1.010, 1.035] | unverified |
| map | medium | 1.024 [1.022, 1.030] | passed | 1.027 [1.018, 1.029] | unverified |
| stencil | medium | 1.035 [1.010, 1.047] | passed | 1.036 [1.025, 1.054] | failed |
| convolution | medium | 1.017 [1.002, 1.032] | passed | 1.060 [1.042, 1.080] | failed |
| sum | medium | 1.006 [1.002, 1.018] | passed | 1.014 [0.998, 1.038] | unverified |
| densef32 | medium | 1.021 [0.998, 4.712] | unverified | 1.007 [0.227, 1.033] | unverified |
| batchf64 | medium | 0.989 [0.939, 1.086] | unverified | 1.080 [1.010, 1.112] | unverified |
| batchmvf64 | medium | 0.997 [0.980, 1.006] | passed | 1.014 [1.012, 1.047] | unverified |
| family | medium | 1.000 [0.994, 1.008] | passed | 1.004 [0.984, 1.034] | unverified |
| add | medium | 1.019 [0.991, 14.341] | unverified | 1.521 [0.079, 21.391] | unverified |
| dot | medium | 1.012 [0.996, 1.032] | passed | 1.011 [0.987, 1.028] | unverified |
| norm | medium | 1.000 [0.996, 1.004] | passed | 1.022 [1.014, 1.025] | unverified |
| complexf64 | medium | 1.643 [0.982, 3.661] | unverified | 1.005 [0.367, 3.061] | unverified |
| transpose | medium | 1.006 [1.003, 1.008] | passed | 1.010 [0.998, 1.011] | passed |
| dense | large | 1.095 [0.740, 1.291] | unverified | 1.117 [1.033, 1.236] | failed |
| strided | large | 1.070 [0.759, 2.229] | unverified | 0.694 [0.469, 1.068] | unverified |
| sparse | large | 0.974 [0.796, 1.196] | unverified | 1.028 [0.684, 1.055] | unverified |
| particles | large | 0.739 [0.588, 1.084] | unverified | 1.376 [0.896, 1.657] | unverified |
| field | large | 0.999 [0.733, 1.572] | unverified | 0.660 [0.600, 1.341] | unverified |
| graph | large | 1.165 [1.160, 1.237] | failed | 2.410 [2.259, 2.434] | failed |
| contract | large | 0.984 [0.962, 1.018] | passed | 1.068 [1.005, 1.119] | unverified |
| checkpoint | large | 0.999 [0.989, 1.009] | passed | 0.996 [0.989, 1.003] | passed |
| map | large | 0.604 [0.582, 8.908] | unverified | 0.992 [0.108, 1.044] | unverified |
| stencil | large | 1.051 [0.584, 1.165] | unverified | 0.930 [0.855, 1.090] | unverified |
| convolution | large | 0.886 [0.590, 1.071] | unverified | 1.159 [1.028, 1.557] | failed |
| sum | large | 1.005 [0.987, 1.020] | passed | 1.031 [1.015, 1.052] | unverified |
| densef32 | large | 0.667 [0.311, 1.007] | passed | 0.950 [0.511, 1.128] | unverified |
| batchf64 | large | 0.960 [0.881, 0.981] | passed | 1.085 [1.018, 1.134] | unverified |
| batchmvf64 | large | 0.962 [0.944, 0.995] | passed | 1.073 [1.049, 1.120] | failed |
| family | large | 0.990 [0.962, 1.037] | passed | 1.048 [0.956, 1.069] | unverified |
| add | large | 1.624 [0.901, 2.196] | unverified | 0.801 [0.453, 1.071] | unverified |
| dot | large | 0.983 [0.896, 1.002] | passed | 1.016 [0.982, 1.179] | unverified |
| norm | large | 0.986 [0.931, 1.005] | passed | 1.022 [1.000, 1.101] | unverified |
| complexf64 | large | 1.087 [0.817, 1.281] | unverified | 1.054 [0.898, 1.238] | unverified |
| transpose | large | 0.997 [0.976, 1.046] | passed | 0.977 [0.924, 1.034] | unverified |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 17.038 | 16.737 | 20.195 |
| integrators | 18.943 | 18.882 | 23.157 |
| fields | 540.285 | 405.575 | 625.635 |
| stochastic | 147.560 | 143.274 | 159.930 |
| network | 50.548 | 47.883 | 60.752 |
| discrete | 35.889 | 32.461 | 46.635 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
