# Wishbone benchmark report

Revision `dd0da9c2ce60cb9be53a533ad31a18ad758fc535`. CPU and CUDA, up to 12 CPU workers.
174 correctness checks, 2940 timed processes and 172 separate diagnostic processes.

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
| Overall | 1.10 | 19 | 33 | 11 |
| Dispatch | 1.05 | 33 | 8 | 22 |
| Collection | 1.02 | 9 | 30 | 24 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 19 | 31 | 13 |
| Dispatch | 1.05 | 33 | 8 | 22 |
| Collection | 1.02 | 12 | 27 | 24 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4733 | faer (12) | 0.07142 | 6.627 [5.471, 6.683] | failed | faer (12) | 0.07142 | 6.627 [5.471, 6.683] |
| strided | small | 0.8396 | ndarray (1) | 0.09238 | 9.089 [8.944, 9.180] | failed | ndarray (1) | 0.09238 | 9.089 [8.944, 9.180] |
| sparse | small | 1.022 | rust-stencil (12) | 0.04338 | 23.567 [23.400, 23.611] | failed | rust-stencil (12) | 0.04338 | 23.567 [23.400, 23.611] |
| particles | small | 0.9763 | rust (1) | 0.006995 | 139.584 [66.514, 142.148] | failed | rust (1) | 0.006995 | 139.584 [66.514, 142.148] |
| field | small | 1.038 | rust (1) | 0.006622 | 156.667 [156.176, 157.509] | failed | rust (1) | 0.006622 | 156.667 [156.176, 157.509] |
| graph | small | 0.4527 | rust (1) | 0.01683 | 26.901 [12.140, 27.187] | failed | rust (1) | 0.01683 | 26.901 [12.140, 27.187] |
| contract | small | 0.5825 | rust (1) | 0.04441 | 13.117 [11.835, 22.069] | failed | rust (1) | 0.04441 | 13.117 [11.835, 22.069] |
| checkpoint | small | 4.425 | rust (1) | 2.615 | 1.692 [1.689, 1.850] | failed | rust (1) | 2.615 | 1.692 [1.689, 1.850] |
| map | small | 0.13 | rust (1) | 0.00294 | 44.217 [42.762, 44.950] | failed | rust (1) | 0.00294 | 44.217 [42.762, 44.950] |
| stencil | small | 0.3052 | rust (1) | 0.009077 | 33.623 [29.364, 48.061] | failed | rust (1) | 0.009077 | 33.623 [29.364, 48.061] |
| convolution | small | 0.2975 | rust (1) | 0.007529 | 39.516 [25.055, 39.752] | failed | rust (1) | 0.007529 | 39.516 [25.055, 39.752] |
| sum | small | 0.1565 | rust (1) | 0.0026 | 60.187 [47.166, 62.378] | failed | rust (1) | 0.0026 | 60.187 [47.166, 62.378] |
| densef32 | small | 0.4637 | faer (12) | 0.04545 | 10.205 [9.195, 10.374] | failed | faer (12) | 0.04545 | 10.205 [9.195, 10.374] |
| batchf64 | small | 0.6431 | rust (1) | 0.1329 | 4.840 [3.455, 4.935] | failed | rust (1) | 0.1329 | 4.840 [3.455, 4.935] |
| batchmvf64 | small | 0.5025 | rust (1) | 0.05547 | 9.058 [4.316, 14.987] | failed | rust (1) | 0.05547 | 9.058 [4.316, 14.987] |
| family | small | 0.3576 | rust (1) | 0.03149 | 11.356 [5.679, 12.727] | failed | rust (1) | 0.03149 | 11.356 [5.679, 12.727] |
| add | small | 0.1406 | rust (1) | 0.003749 | 37.495 [31.600, 49.999] | failed | rust (1) | 0.003749 | 37.495 [31.600, 49.999] |
| dot | small | 0.1273 | ndarray (1) | 0.004136 | 30.776 [26.048, 30.982] | failed | ndarray (1) | 0.004136 | 30.776 [26.048, 30.982] |
| norm | small | 0.3541 | ndarray (1) | 0.0039 | 90.815 [90.677, 90.913] | failed | ndarray (1) | 0.0039 | 90.815 [90.677, 90.913] |
| complexf64 | small | 0.5132 | faer (12) | 0.0816 | 6.290 [3.968, 6.404] | failed | faer (12) | 0.0816 | 6.290 [3.968, 6.404] |
| transpose | small | 0.5004 | transpose (1) | 0.02836 | 17.644 [14.992, 18.195] | failed | transpose (1) | 0.02836 | 17.644 [14.992, 18.195] |
| dense | medium | 25.33 | faer (12) | 23.08 | 1.098 [1.025, 72.836] | unverified | faer (12) | 23.08 | 1.098 [0.993, 72.836] |
| strided | medium | 31.02 | gpu (1) | 27.24 | 1.139 [1.080, 26.747] | unverified | faer (12) | 28.41 | 1.092 [1.053, 13.451] |
| sparse | medium | 2.453 | fixed (12) | 2.284 | 1.074 [1.073, 1.078] | passed | rust-stencil (12) | 4.981 | 0.492 [0.465, 0.534] |
| particles | medium | 19.08 | rust (1) | 13.36 | 1.428 [1.402, 1.580] | failed | rust (1) | 13.36 | 1.428 [1.402, 1.580] |
| field | medium | 4.01 | ndarray (1) | 1.327 | 3.021 [2.967, 3.031] | failed | ndarray (1) | 1.327 | 3.021 [2.967, 3.031] |
| graph | medium | 0.4559 | fixed (12) | 0.1794 | 2.541 [2.439, 2.616] | failed | rust (1) | 1.199 | 0.380 [0.318, 0.388] |
| contract | medium | 8.253 | faer (12) | 6.705 | 1.231 [1.119, 1.242] | failed | faer (12) | 6.705 | 1.231 [1.119, 1.242] |
| checkpoint | medium | 56.76 | rust (1) | 55.14 | 1.030 [1.026, 1.036] | passed | rust (1) | 55.14 | 1.030 [1.026, 1.036] |
| map | medium | 0.8868 | rust (1) | 0.7409 | 1.197 [1.191, 1.226] | failed | rust (1) | 0.7409 | 1.197 [1.191, 1.226] |
| stencil | medium | 1.463 | ndarray (1) | 1.335 | 1.096 [1.044, 1.099] | passed | ndarray (1) | 1.335 | 1.096 [1.044, 1.099] |
| convolution | medium | 1.502 | ndarray (1) | 1.38 | 1.088 [1.061, 1.128] | unverified | ndarray (1) | 1.38 | 1.088 [1.061, 1.128] |
| sum | medium | 4.629 | ndarray (1) | 4.286 | 1.080 [1.050, 1.201] | unverified | ndarray (1) | 4.286 | 1.080 [1.050, 1.201] |
| densef32 | medium | 18.87 | gpu (1) | 18.28 | 1.032 [1.010, 1.147] | unverified | cublas-pinned (1) | 18.3 | 1.031 [0.959, 1.147] |
| batchf64 | medium | 41.47 | fixed (12) | 41.4 | 1.002 [0.978, 1.042] | passed | faer (12) | 159.1 | 0.261 [0.254, 0.271] |
| batchmvf64 | medium | 30.63 | fixed (12) | 30.29 | 1.011 [0.999, 1.043] | passed | cublas-pinned (1) | 101.4 | 0.302 [0.287, 0.309] |
| family | medium | 20.3 | rust (1) | 16.04 | 1.265 [1.224, 1.964] | failed | rust (1) | 16.04 | 1.265 [1.224, 1.964] |
| add | medium | 3.6 | fixed (12) | 2.228 | 1.616 [1.094, 1.960] | unverified | ndarray (1) | 4.392 | 0.820 [0.550, 1.768] |
| dot | medium | 8.065 | ndarray (1) | 7.872 | 1.025 [1.010, 1.040] | passed | ndarray (1) | 7.872 | 1.025 [1.008, 1.040] |
| norm | medium | 8.685 | ndarray (1) | 6.032 | 1.440 [1.417, 1.449] | failed | ndarray (1) | 6.032 | 1.440 [1.417, 1.449] |
| complexf64 | medium | 127.7 | faer (12) | 52.12 | 2.451 [1.104, 18.554] | failed | faer (12) | 52.12 | 2.451 [1.104, 10.734] |
| transpose | medium | 5.227 | ndarray (1) | 4.737 | 1.104 [1.101, 1.114] | failed | ndarray (1) | 4.737 | 1.104 [1.101, 1.114] |
| dense | large | 239.6 | gpu (1) | 238.1 | 1.006 [1.001, 1.009] | passed | faer (12) | 349.8 | 0.685 [0.505, 0.945] |
| strided | large | 239.8 | gpu (1) | 238.7 | 1.005 [1.000, 1.008] | passed | faer (12) | 253.8 | 0.945 [0.906, 0.964] |
| sparse | large | 13.56 | fixed (12) | 8.68 | 1.562 [0.950, 1.805] | unverified | rust-stencil (12) | 13.71 | 0.989 [0.596, 1.302] |
| particles | large | 96.29 | fixed (12) | 115.6 | 0.833 [0.567, 1.139] | unverified | rust (1) | 235.1 | 0.410 [0.390, 0.497] |
| field | large | 11.24 | fixed (12) | 11.58 | 0.970 [0.800, 1.049] | passed | rust (12) | 13.91 | 0.808 [0.799, 0.814] |
| graph | large | 0.442 | fixed (12) | 0.1802 | 2.452 [2.419, 2.469] | failed | rust (1) | 19.27 | 0.023 [0.023, 0.023] |
| contract | large | 28.49 | fixed (12) | 28.15 | 1.012 [0.987, 1.036] | passed | faer (12) | 49.99 | 0.570 [0.566, 0.579] |
| checkpoint | large | 1693 | fixed (12) | 1689 | 1.002 [1.000, 1.005] | passed | rust (1) | 1743 | 0.971 [0.967, 0.972] |
| map | large | 3.012 | fixed (12) | 2.985 | 1.009 [0.897, 1.031] | passed | rust (12) | 9.444 | 0.319 [0.316, 0.324] |
| stencil | large | 4.172 | fixed (12) | 4.141 | 1.008 [0.988, 1.197] | unverified | rust (12) | 13.85 | 0.301 [0.294, 0.359] |
| convolution | large | 4.119 | fixed (12) | 4.092 | 1.007 [0.979, 1.034] | passed | rust (12) | 13.79 | 0.299 [0.297, 0.304] |
| sum | large | 16.44 | gpu (1) | 14.63 | 1.124 [1.104, 1.211] | failed | ndarray (1) | 124.8 | 0.132 [0.128, 0.140] |
| densef32 | large | 66.32 | cublas-pinned (1) | 64.71 | 1.025 [1.008, 1.050] | passed | cublas-pinned (1) | 64.71 | 1.025 [1.002, 1.050] |
| batchf64 | large | 212.1 | faer (12) | 205.7 | 1.031 [1.016, 1.057] | passed | faer (12) | 205.7 | 1.031 [1.003, 1.057] |
| batchmvf64 | large | 33.94 | gpu (1) | 33.14 | 1.024 [1.000, 1.055] | passed | cublas-pinned (1) | 34.04 | 0.997 [0.977, 1.027] |
| family | large | 144.8 | fixed (12) | 151.5 | 0.956 [0.736, 1.043] | passed | rust (1) | 345.1 | 0.420 [0.411, 0.445] |
| add | large | 13.19 | fixed (12) | 18.03 | 0.732 [0.704, 1.222] | unverified | rust (1) | 142.5 | 0.093 [0.089, 0.181] |
| dot | large | 22.02 | cublas-pinned (1) | 19.79 | 1.112 [1.104, 1.205] | failed | cublas-pinned (1) | 19.79 | 1.112 [1.104, 1.205] |
| norm | large | 30.55 | gpu (1) | 28.17 | 1.084 [1.024, 1.119] | unverified | cublas-pinned (1) | 122 | 0.250 [0.243, 0.258] |
| complexf64 | large | 720.2 | gpu (1) | 715 | 1.007 [1.002, 1.016] | passed | faer (12) | 817.2 | 0.881 [0.837, 0.913] |
| transpose | large | 151.9 | fixed (12) | 151.5 | 1.002 [0.987, 1.019] | passed | ndarray (1) | 655.8 | 0.232 [0.220, 0.236] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.056 [1.048, 1.059] | unverified | 1.220 [1.213, 1.236] | failed |
| strided | small | 1.029 [1.022, 1.037] | passed | 1.112 [1.091, 1.133] | failed |
| sparse | small | 1.036 [1.025, 1.047] | passed | 1.170 [1.162, 1.175] | failed |
| particles | small | 1.075 [1.010, 1.092] | unverified | 1.291 [1.277, 1.341] | failed |
| field | small | 1.074 [1.072, 1.086] | failed | 1.470 [1.438, 2.204] | failed |
| graph | small | 1.129 [1.109, 1.143] | failed | 2.404 [2.336, 2.623] | failed |
| contract | small | 1.033 [1.020, 1.042] | passed | 1.155 [1.149, 1.190] | failed |
| checkpoint | small | 1.013 [1.009, 1.019] | passed | 1.090 [1.087, 1.092] | failed |
| map | small | 1.220 [1.192, 1.242] | failed | 1.855 [1.765, 4.127] | failed |
| stencil | small | 1.090 [1.047, 1.119] | unverified | 1.312 [1.267, 1.765] | failed |
| convolution | small | 1.084 [1.072, 1.100] | failed | 1.314 [1.309, 1.368] | failed |
| sum | small | 1.127 [1.081, 1.282] | failed | 2.599 [1.793, 3.525] | failed |
| densef32 | small | 1.060 [1.047, 1.078] | unverified | 1.184 [1.173, 1.194] | failed |
| batchf64 | small | 1.024 [0.678, 1.737] | unverified | 1.187 [0.726, 1.252] | unverified |
| batchmvf64 | small | 1.050 [0.958, 1.066] | unverified | 1.200 [1.193, 1.219] | failed |
| family | small | 1.055 [0.564, 1.090] | unverified | 1.211 [1.193, 1.246] | failed |
| add | small | 0.758 [0.513, 1.289] | unverified | 1.721 [1.668, 1.767] | failed |
| dot | small | 1.373 [1.332, 1.377] | failed | 2.059 [2.047, 2.162] | failed |
| norm | small | 0.921 [0.574, 1.084] | unverified | 1.241 [1.227, 1.286] | failed |
| complexf64 | small | 1.033 [0.770, 1.049] | passed | 1.172 [1.152, 1.184] | failed |
| transpose | small | 1.053 [0.873, 1.068] | unverified | 1.196 [1.168, 1.254] | failed |
| dense | medium | 0.919 [0.052, 1.016] | passed | 1.058 [1.006, 15.277] | unverified |
| strided | medium | 0.994 [0.979, 1.015] | passed | 1.025 [1.006, 8.864] | unverified |
| sparse | medium | 0.902 [0.627, 1.019] | passed | 1.079 [1.077, 1.086] | failed |
| particles | medium | 1.005 [0.953, 1.026] | passed | 1.042 [1.023, 1.058] | failed |
| field | medium | 1.014 [1.013, 1.014] | passed | 1.103 [1.101, 1.104] | failed |
| graph | medium | 1.157 [1.153, 1.158] | failed | 2.441 [2.433, 2.473] | failed |
| contract | medium | 1.002 [1.001, 1.005] | passed | 1.013 [1.008, 1.017] | passed |
| checkpoint | medium | 1.002 [0.993, 1.007] | passed | 1.007 [1.005, 1.013] | passed |
| map | medium | 1.020 [1.013, 1.030] | passed | 1.073 [1.058, 1.343] | failed |
| stencil | medium | 1.018 [1.008, 1.031] | passed | 1.043 [1.025, 1.059] | failed |
| convolution | medium | 1.021 [1.018, 1.031] | passed | 1.105 [1.067, 1.123] | failed |
| sum | medium | 0.927 [0.837, 1.014] | passed | 1.005 [0.966, 1.044] | unverified |
| densef32 | medium | 0.223 [0.132, 1.544] | unverified | 0.664 [0.280, 2.649] | unverified |
| batchf64 | medium | 0.962 [0.912, 1.033] | passed | 1.035 [0.983, 1.082] | unverified |
| batchmvf64 | medium | 1.005 [0.995, 1.022] | passed | 1.007 [1.002, 1.021] | unverified |
| family | medium | 0.988 [0.766, 1.020] | passed | 1.024 [0.986, 1.139] | unverified |
| add | medium | 0.495 [0.050, 1.024] | passed | 1.066 [0.963, 1.938] | unverified |
| dot | medium | 1.002 [1.000, 1.019] | passed | 1.007 [1.002, 1.019] | passed |
| norm | medium | 0.996 [0.992, 1.017] | passed | 1.037 [1.019, 1.064] | unverified |
| complexf64 | medium | 0.636 [0.327, 1.531] | unverified | 0.493 [0.148, 1.012] | passed |
| transpose | medium | 1.003 [0.915, 1.007] | passed | 1.010 [1.004, 1.013] | passed |
| dense | large | 1.012 [0.719, 1.269] | unverified | 1.334 [1.037, 1.627] | failed |
| strided | large | 0.991 [0.917, 1.025] | passed | 1.047 [0.952, 1.147] | unverified |
| sparse | large | 0.970 [0.614, 1.212] | unverified | 1.020 [0.873, 1.121] | unverified |
| particles | large | 0.839 [0.717, 1.058] | unverified | 1.373 [0.766, 1.574] | unverified |
| field | large | 1.046 [0.885, 1.465] | unverified | 0.967 [0.692, 1.038] | unverified |
| graph | large | 1.150 [1.138, 1.157] | failed | 2.482 [2.428, 2.558] | failed |
| contract | large | 0.989 [0.942, 0.994] | passed | 1.023 [1.001, 1.056] | unverified |
| checkpoint | large | 0.996 [0.995, 0.998] | passed | 1.003 [0.999, 1.007] | passed |
| map | large | 1.011 [1.002, 1.133] | unverified | 1.047 [0.917, 1.742] | unverified |
| stencil | large | 0.996 [0.991, 1.007] | passed | 1.016 [0.996, 1.044] | unverified |
| convolution | large | 0.987 [0.965, 1.002] | passed | 1.020 [1.010, 1.038] | unverified |
| sum | large | 0.997 [0.987, 1.007] | passed | 1.042 [1.020, 1.086] | failed |
| densef32 | large | 1.070 [0.551, 1.224] | unverified | 0.852 [0.685, 0.948] | passed |
| batchf64 | large | 1.009 [0.990, 1.037] | passed | 1.018 [0.941, 1.035] | unverified |
| batchmvf64 | large | 1.010 [0.989, 1.014] | passed | 1.005 [0.995, 1.012] | passed |
| family | large | 1.033 [0.971, 1.330] | unverified | 0.952 [0.741, 1.024] | unverified |
| add | large | 1.112 [0.802, 1.339] | unverified | 0.726 [0.688, 1.221] | unverified |
| dot | large | 1.010 [0.975, 1.066] | unverified | 1.082 [1.015, 1.150] | unverified |
| norm | large | 0.999 [0.977, 1.024] | passed | 0.994 [0.981, 1.008] | passed |
| complexf64 | large | 1.849 [0.940, 2.105] | unverified | 0.535 [0.474, 1.300] | unverified |
| transpose | large | 0.990 [0.974, 0.998] | passed | 1.023 [1.011, 1.051] | unverified |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
