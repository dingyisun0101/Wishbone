# Wishbone benchmark report

Revision `12ed997b7588f216b76bd96ffd3a7232d864c56c`. CPU and CUDA, up to 12 CPU workers.
174 correctness checks, 2436 timed processes and 172 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,162 entries. 817 of 817 executable entries passed in 463 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,345 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 625 | 625 | 625 |
| Functions | 9 | 9 | 9 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 129 | 129 | 129 |
| Constants | 52 | 52 | 52 |

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Timing criteria

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 27 | 23 | 13 |
| Dispatch | 1.05 | 22 | 3 | 38 |
| Collection | 1.02 | 8 | 11 | 44 |

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4728 | faer (12) | 0.593 | 0.797 [0.702, 2.097] | unverified | faer (12) | 0.593 | 0.797 [0.702, 2.097] |
| strided | small | 0.8401 | faer (12) | 0.4373 | 1.921 [1.020, 4.976] | unverified | faer (12) | 0.4373 | 1.921 [1.020, 4.976] |
| sparse | small | 1.039 | rust-stencil (12) | 0.3021 | 3.438 [3.262, 13.136] | failed | rust-stencil (12) | 0.3021 | 3.438 [3.262, 13.136] |
| particles | small | 1.022 | rust (1) | 0.008649 | 118.182 [24.799, 121.438] | failed | rust (1) | 0.008649 | 118.182 [24.799, 121.438] |
| field | small | 1.042 | rust (12) | 0.02195 | 47.444 [31.883, 65.692] | failed | rust (12) | 0.02195 | 47.444 [31.883, 65.692] |
| graph | small | 0.5316 | rust (1) | 0.03599 | 14.773 [7.626, 25.457] | failed | rust (1) | 0.03599 | 14.773 [7.626, 25.457] |
| contract | small | 0.6017 | rust (1) | 0.1281 | 4.699 [3.218, 15.238] | failed | rust (1) | 0.1281 | 4.699 [3.218, 15.238] |
| checkpoint | small | 4.402 | rust (1) | 7.167 | 0.614 [0.350, 1.110] | unverified | rust (1) | 7.167 | 0.614 [0.350, 0.979] |
| map | small | 0.1351 | ndarray (1) | 0.006754 | 19.999 [14.845, 28.639] | failed | ndarray (1) | 0.006754 | 19.999 [14.845, 28.639] |
| stencil | small | 0.3046 | rust (1) | 0.01058 | 28.783 [23.828, 29.568] | failed | rust (1) | 0.01058 | 28.783 [23.828, 29.568] |
| convolution | small | 0.3059 | rust (1) | 0.01126 | 27.162 [7.519, 31.472] | failed | rust (1) | 0.01126 | 27.162 [7.519, 31.472] |
| sum | small | 0.1568 | rust (1) | 0.00698 | 22.460 [7.195, 34.249] | failed | rust (1) | 0.00698 | 22.460 [7.195, 34.249] |
| densef32 | small | 0.4717 | faer (12) | 0.177 | 2.665 [1.241, 3.974] | failed | faer (12) | 0.177 | 2.665 [1.241, 3.974] |
| batchf64 | small | 0.6416 | ndarray (1) | 0.84 | 0.764 [0.615, 2.049] | unverified | ndarray (1) | 0.84 | 0.764 [0.463, 2.049] |
| batchmvf64 | small | 0.5004 | rust (1) | 0.5079 | 0.985 [0.975, 1.880] | unverified | rust (1) | 0.5079 | 0.985 [0.975, 1.880] |
| family | small | 0.3757 | rust (1) | 0.0674 | 5.575 [1.828, 8.520] | failed | rust (1) | 0.0674 | 5.575 [1.828, 8.520] |
| add | small | 0.1409 | rust (1) | 0.008401 | 16.766 [11.425, 22.321] | failed | rust (1) | 0.008401 | 16.766 [11.425, 22.321] |
| dot | small | 0.1326 | ndarray (1) | 0.01129 | 11.739 [4.067, 19.041] | failed | ndarray (1) | 0.01129 | 11.739 [4.067, 19.041] |
| norm | small | 0.3495 | ndarray (1) | 0.02795 | 12.505 [9.648, 46.924] | failed | ndarray (1) | 0.02795 | 12.505 [9.648, 46.924] |
| complexf64 | small | 0.5237 | faer (12) | 0.3987 | 1.314 [0.962, 2.507] | unverified | faer (12) | 0.3987 | 1.314 [0.962, 2.507] |
| transpose | small | 0.4954 | transpose (1) | 0.06946 | 7.132 [5.534, 9.365] | failed | transpose (1) | 0.06946 | 7.132 [5.534, 9.365] |
| dense | medium | 27.06 | faer (12) | 21.62 | 1.252 [1.239, 1.260] | failed | faer (12) | 21.62 | 1.252 [1.239, 1.260] |
| strided | medium | 27.54 | gpu (1) | 27.16 | 1.014 [1.003, 1.017] | passed | faer (12) | 28.41 | 0.969 [0.950, 0.974] |
| sparse | medium | 2.476 | fixed (12) | 4.511 | 0.549 [0.538, 1.061] | passed | rust-stencil (12) | 6.048 | 0.409 [0.392, 0.418] |
| particles | medium | 66.17 | rust (1) | 13.53 | 4.890 [2.856, 4.987] | failed | rust (1) | 13.53 | 4.890 [2.856, 4.987] |
| field | medium | 3.987 | ndarray (1) | 1.403 | 2.842 [2.605, 3.003] | failed | ndarray (1) | 1.403 | 2.842 [2.605, 3.003] |
| graph | medium | 0.5023 | fixed (12) | 0.2482 | 2.024 [2.011, 2.040] | failed | rust (1) | 1.234 | 0.407 [0.229, 0.421] |
| contract | medium | 8.165 | faer (12) | 11.86 | 0.688 [0.672, 1.209] | unverified | faer (12) | 11.86 | 0.688 [0.571, 1.209] |
| checkpoint | medium | 56.89 | rust (1) | 55.87 | 1.018 [0.946, 1.033] | passed | rust (1) | 55.87 | 1.018 [0.894, 1.033] |
| map | medium | 0.8849 | rust (1) | 1.778 | 0.498 [0.485, 0.502] | passed | rust (1) | 1.778 | 0.498 [0.485, 0.502] |
| stencil | medium | 1.453 | fixed (12) | 1.459 | 0.995 [0.962, 1.041] | passed | ndarray (1) | 1.634 | 0.889 [0.716, 1.041] |
| convolution | medium | 1.468 | ndarray (1) | 1.416 | 1.037 [1.025, 1.061] | passed | ndarray (1) | 1.416 | 1.037 [0.983, 1.061] |
| sum | medium | 4.5 | ndarray (1) | 4.383 | 1.027 [0.623, 1.033] | passed | ndarray (1) | 4.383 | 1.027 [0.623, 1.033] |
| densef32 | medium | 18.66 | cublas-pinned (1) | 17.66 | 1.057 [1.051, 1.060] | passed | cublas-pinned (1) | 17.66 | 1.057 [1.051, 1.060] |
| batchf64 | medium | 39.04 | fixed (12) | 38.8 | 1.006 [0.869, 1.057] | passed | faer (12) | 156.2 | 0.250 [0.245, 0.252] |
| batchmvf64 | medium | 31.44 | fixed (12) | 31.2 | 1.008 [0.987, 1.026] | passed | cublas-pinned (1) | 99.8 | 0.315 [0.305, 0.317] |
| family | medium | 20.89 | rust (1) | 20.47 | 1.020 [0.914, 1.242] | unverified | rust (1) | 20.47 | 1.020 [0.749, 1.242] |
| add | medium | 9.17 | ndarray (1) | 5.983 | 1.533 [1.333, 1.997] | failed | ndarray (1) | 5.983 | 1.533 [1.333, 1.997] |
| dot | medium | 7.98 | ndarray (1) | 7.878 | 1.013 [0.877, 1.030] | passed | ndarray (1) | 7.878 | 1.013 [0.612, 1.030] |
| norm | medium | 8.605 | fixed (12) | 9.19 | 0.936 [0.907, 1.408] | unverified | ndarray (1) | 9.252 | 0.930 [0.906, 1.408] |
| complexf64 | medium | 57.83 | faer (12) | 51 | 1.134 [1.020, 1.149] | unverified | faer (12) | 51 | 1.134 [0.992, 1.149] |
| transpose | medium | 5.223 | ndarray (1) | 8.924 | 0.585 [0.542, 1.104] | unverified | ndarray (1) | 8.924 | 0.585 [0.401, 1.104] |
| dense | large | 239.9 | gpu (1) | 232 | 1.034 [1.001, 1.051] | passed | faer (12) | 248.8 | 0.964 [0.933, 0.982] |
| strided | large | 232.8 | gpu (1) | 232.4 | 1.001 [0.996, 1.003] | passed | faer (12) | 255.3 | 0.912 [0.909, 0.914] |
| sparse | large | 22.39 | rust-stencil (12) | 13.65 | 1.641 [1.637, 1.650] | failed | rust-stencil (12) | 13.65 | 1.641 [1.637, 1.650] |
| particles | large | 291.9 | fixed (12) | 201 | 1.452 [1.431, 1.469] | failed | rust (1) | 217.5 | 1.342 [1.333, 1.352] |
| field | large | 10.69 | fixed (12) | 10.31 | 1.037 [1.033, 1.052] | passed | rust (12) | 14.05 | 0.761 [0.756, 0.773] |
| graph | large | 0.5068 | fixed (12) | 0.2505 | 2.023 [2.009, 2.031] | failed | rust (1) | 19 | 0.027 [0.027, 0.027] |
| contract | large | 27.54 | fixed (12) | 28 | 0.983 [0.970, 1.044] | passed | faer (12) | 50.56 | 0.545 [0.538, 0.570] |
| checkpoint | large | 1743 | rust (1) | 1731 | 1.007 [0.997, 1.011] | passed | rust (1) | 1731 | 1.007 [0.997, 1.011] |
| map | large | 2.927 | fixed (12) | 2.945 | 0.994 [0.983, 1.032] | passed | rust (12) | 9.108 | 0.321 [0.319, 0.328] |
| stencil | large | 3.955 | fixed (12) | 3.918 | 1.009 [0.999, 1.015] | passed | rust (12) | 14.06 | 0.281 [0.280, 0.282] |
| convolution | large | 3.962 | fixed (12) | 3.99 | 0.993 [0.983, 1.017] | passed | rust (12) | 13.63 | 0.291 [0.270, 0.296] |
| sum | large | 14.81 | gpu (1) | 14.72 | 1.006 [0.994, 1.017] | passed | ndarray (1) | 111.9 | 0.132 [0.108, 0.141] |
| densef32 | large | 63.6 | cublas-pinned (1) | 62.74 | 1.014 [1.013, 1.015] | passed | cublas-pinned (1) | 62.74 | 1.014 [1.013, 1.015] |
| batchf64 | large | 230.3 | faer (12) | 194 | 1.187 [0.989, 1.328] | unverified | faer (12) | 194 | 1.187 [0.989, 1.328] |
| batchmvf64 | large | 32.99 | cublas-pinned (1) | 31.67 | 1.042 [1.022, 1.053] | passed | cublas-pinned (1) | 31.67 | 1.042 [1.009, 1.053] |
| family | large | 145.2 | fixed (12) | 144.1 | 1.008 [0.989, 1.025] | passed | rust (1) | 323.7 | 0.448 [0.409, 0.457] |
| add | large | 36.45 | fixed (12) | 35.77 | 1.019 [0.998, 1.083] | passed | ndarray (1) | 126.2 | 0.289 [0.283, 0.306] |
| dot | large | 20.43 | cublas-pinned (1) | 19.24 | 1.062 [1.010, 1.105] | unverified | cublas-pinned (1) | 19.24 | 1.062 [0.976, 1.105] |
| norm | large | 28.32 | gpu (1) | 27.34 | 1.036 [1.006, 1.072] | passed | cublas-pinned (1) | 117 | 0.242 [0.226, 0.245] |
| complexf64 | large | 702.1 | gpu (1) | 701.8 | 1.000 [1.000, 1.001] | passed | faer (12) | 782 | 0.898 [0.898, 0.898] |
| transpose | large | 154.6 | fixed (12) | 148.1 | 1.044 [1.032, 1.072] | passed | ndarray (1) | 596.2 | 0.259 [0.257, 0.265] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 2.379 [0.765, 10.936] | unverified | 0.565 [0.243, 0.874] | passed |
| strided | small | 0.449 [0.433, 1.458] | unverified | 2.044 [0.716, 2.512] | unverified |
| sparse | small | 1.119 [0.570, 2.615] | unverified | 1.082 [0.759, 1.183] | unverified |
| particles | small | 3.388 [0.896, 5.010] | unverified | 0.546 [0.359, 1.485] | unverified |
| field | small | 0.872 [0.393, 1.442] | unverified | 1.389 [0.635, 1.543] | unverified |
| graph | small | 1.118 [0.374, 1.698] | unverified | 1.859 [1.192, 4.039] | failed |
| contract | small | 1.613 [0.656, 4.880] | unverified | 0.572 [0.455, 0.850] | passed |
| checkpoint | small | 1.186 [0.591, 1.803] | unverified | 1.108 [0.700, 2.355] | unverified |
| map | small | 0.568 [0.359, 1.263] | unverified | 1.214 [0.275, 2.759] | unverified |
| stencil | small | 1.055 [0.675, 2.079] | unverified | 1.717 [0.991, 5.910] | unverified |
| convolution | small | 0.513 [0.210, 1.022] | passed | 1.034 [0.805, 2.622] | unverified |
| sum | small | 1.839 [0.252, 9.624] | unverified | 0.874 [0.235, 1.820] | unverified |
| densef32 | small | 1.075 [0.497, 2.394] | unverified | 0.703 [0.237, 2.286] | unverified |
| batchf64 | small | 0.919 [0.111, 1.907] | unverified | 1.433 [1.303, 2.953] | failed |
| batchmvf64 | small | 0.716 [0.568, 3.344] | unverified | 1.894 [0.142, 3.215] | unverified |
| family | small | 0.484 [0.142, 1.819] | unverified | 5.829 [0.509, 10.763] | unverified |
| add | small | 1.284 [0.401, 2.047] | unverified | 1.997 [1.485, 8.544] | failed |
| dot | small | 0.882 [0.264, 3.354] | unverified | 1.348 [0.378, 2.567] | unverified |
| norm | small | 0.436 [0.219, 0.916] | passed | 1.388 [0.879, 2.710] | unverified |
| complexf64 | small | 0.804 [0.489, 3.185] | unverified | 0.983 [0.585, 2.008] | unverified |
| transpose | small | 1.077 [0.847, 1.851] | unverified | 1.214 [0.971, 2.022] | unverified |
| dense | medium | 0.988 [0.565, 1.504] | unverified | 1.019 [0.736, 1.043] | unverified |
| strided | medium | 0.993 [0.482, 1.005] | passed | 1.173 [1.002, 2.207] | unverified |
| sparse | medium | 1.026 [0.537, 2.004] | unverified | 0.662 [0.536, 2.039] | unverified |
| particles | medium | 0.992 [0.975, 1.006] | passed | 1.130 [1.117, 1.145] | failed |
| field | medium | 1.025 [1.016, 1.080] | unverified | 1.170 [1.073, 1.309] | failed |
| graph | medium | 1.086 [1.044, 1.112] | unverified | 2.068 [2.031, 2.094] | failed |
| contract | medium | 1.478 [1.004, 1.522] | unverified | 0.687 [0.652, 1.068] | unverified |
| checkpoint | medium | 0.968 [0.851, 1.173] | unverified | 0.985 [0.845, 1.047] | unverified |
| map | medium | 2.255 [1.590, 2.301] | failed | 0.647 [0.454, 1.641] | unverified |
| stencil | medium | 1.040 [0.790, 1.089] | unverified | 1.025 [0.997, 1.063] | unverified |
| convolution | medium | 1.036 [0.836, 1.069] | unverified | 1.094 [1.051, 1.495] | failed |
| sum | medium | 0.984 [0.886, 1.575] | unverified | 0.715 [0.404, 1.029] | unverified |
| densef32 | medium | 1.050 [1.019, 1.439] | unverified | 1.000 [0.792, 1.213] | unverified |
| batchf64 | medium | 0.995 [0.575, 1.095] | unverified | 1.147 [0.974, 1.874] | unverified |
| batchmvf64 | medium | 0.995 [0.977, 1.016] | passed | 1.022 [0.993, 1.054] | unverified |
| family | medium | 0.733 [0.598, 0.950] | passed | 0.980 [0.655, 1.014] | passed |
| add | medium | 1.515 [1.079, 1.830] | failed | 0.728 [0.629, 1.033] | unverified |
| dot | medium | 0.988 [0.679, 1.437] | unverified | 1.166 [0.683, 1.515] | unverified |
| norm | medium | 1.030 [0.587, 1.164] | unverified | 0.975 [0.873, 1.107] | unverified |
| complexf64 | medium | 1.006 [0.998, 1.018] | passed | 1.003 [0.983, 1.030] | unverified |
| transpose | medium | 0.813 [0.761, 0.946] | passed | 0.708 [0.549, 1.007] | passed |
| dense | large | 0.995 [0.986, 1.005] | passed | 1.020 [0.991, 1.109] | unverified |
| strided | large | 0.977 [0.968, 1.105] | unverified | 1.020 [0.980, 1.050] | unverified |
| sparse | large | 1.005 [0.992, 1.010] | passed | 0.969 [0.963, 0.971] | passed |
| particles | large | 1.008 [0.989, 1.021] | passed | 1.454 [1.448, 1.462] | failed |
| field | large | 1.004 [0.999, 1.010] | passed | 1.067 [1.041, 1.073] | failed |
| graph | large | 1.084 [1.073, 1.100] | failed | 2.033 [2.010, 2.041] | failed |
| contract | large | 1.059 [1.000, 1.070] | unverified | 0.987 [0.959, 1.057] | unverified |
| checkpoint | large | 0.993 [0.985, 1.002] | passed | 1.004 [1.002, 1.012] | passed |
| map | large | 0.995 [0.980, 1.006] | passed | 0.993 [0.980, 1.011] | passed |
| stencil | large | 0.996 [0.985, 1.015] | passed | 1.029 [1.017, 1.037] | unverified |
| convolution | large | 0.995 [0.585, 1.014] | passed | 1.020 [1.005, 1.041] | unverified |
| sum | large | 1.004 [0.952, 1.057] | unverified | 1.080 [1.015, 1.405] | unverified |
| densef32 | large | 1.179 [0.907, 1.250] | unverified | 1.008 [0.961, 1.113] | unverified |
| batchf64 | large | 1.001 [0.946, 1.116] | unverified | 0.991 [0.907, 1.040] | unverified |
| batchmvf64 | large | 1.014 [0.994, 1.028] | passed | 0.983 [0.943, 1.029] | unverified |
| family | large | 1.000 [0.980, 1.020] | passed | 1.036 [0.986, 1.101] | unverified |
| add | large | 0.999 [0.923, 1.025] | passed | 1.016 [1.002, 1.049] | unverified |
| dot | large | 1.009 [0.959, 1.051] | unverified | 0.939 [0.930, 0.993] | passed |
| norm | large | 0.996 [0.987, 1.007] | passed | 1.012 [0.992, 1.027] | unverified |
| complexf64 | large | 1.007 [0.940, 1.048] | passed | 0.985 [0.963, 1.029] | unverified |
| transpose | large | 0.990 [0.976, 1.011] | passed | 1.038 [1.026, 1.039] | failed |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
