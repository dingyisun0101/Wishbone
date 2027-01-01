# Wishbone benchmark report

Revision `a94382a7c1a7341d862ef721e33a839279330e63`. CPU and CUDA, up to 12 CPU workers.
174 correctness checks, 2940 timed processes and 172 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,443 entries. 894 of 894 executable entries passed in 473 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,549 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 689 | 689 | 689 |
| Functions | 10 | 10 | 10 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 137 | 137 | 137 |
| Constants | 56 | 56 | 56 |

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Sustained performance

**Timing outcome — passed.** 21 passed, 0 failed and 0 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 234.63 | faer (12) | 247.16 | 0.9493 [0.9408, 0.9874] | passed |
| strided | 243.4 | faer (12) | 253.91 | 0.9586 [0.9171, 0.9641] | passed |
| sparse | 7.9318 | rust-stencil (12) | 13.444 | 0.5900 [0.5797, 0.5950] | passed |
| particles | 87.301 | rust (1) | 218.99 | 0.3987 [0.3966, 0.4015] | passed |
| field | 10.545 | rust (12) | 13.334 | 0.7908 [0.7856, 0.8005] | passed |
| graph | 0.28808 | rust (1) | 18.956 | 0.0152 [0.0148, 0.0156] | passed |
| contract | 26.147 | faer (12) | 49.448 | 0.5288 [0.5201, 0.5356] | passed |
| checkpoint | 1677.7 | rust (1) | 1731.6 | 0.9689 [0.9682, 0.9692] | passed |
| map | 2.9717 | rust (12) | 9.1319 | 0.3254 [0.3205, 0.3338] | passed |
| stencil | 4.0097 | rust (12) | 13.306 | 0.3014 [0.2972, 0.3040] | passed |
| convolution | 3.9479 | rust (12) | 13.315 | 0.2965 [0.2940, 0.2982] | passed |
| sum | 14.775 | ndarray (1) | 113.4 | 0.1303 [0.1279, 0.1312] | passed |
| densef32 | 63.714 | cublas-pinned (1) | 62.756 | 1.0153 [1.0116, 1.0162] | passed |
| batchf64 | 198.32 | faer (12) | 197.86 | 1.0023 [0.9901, 1.0243] | passed |
| batchmvf64 | 31.536 | cublas-pinned (1) | 30.791 | 1.0242 [1.0045, 1.0295] | passed |
| family | 141.71 | rust (1) | 325.12 | 0.4359 [0.3985, 0.4366] | passed |
| add | 12.422 | ndarray (1) | 127.52 | 0.0974 [0.0969, 0.0984] | passed |
| dot | 17.465 | cublas-pinned (1) | 19.804 | 0.8819 [0.8263, 0.9256] | passed |
| norm | 28.396 | cublas-pinned (1) | 120.78 | 0.2351 [0.2269, 0.2453] | passed |
| complexf64 | 702.67 | faer (12) | 779.77 | 0.9011 [0.8997, 0.9152] | passed |
| transpose | 150.81 | ndarray (1) | 595.04 | 0.2535 [0.2526, 0.2543] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 27 | 34 | 2 |
| Dispatch | 1.05 | 37 | 9 | 17 |
| Collection | 1.02 | 16 | 32 | 15 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 30 | 31 | 2 |
| Dispatch | 1.05 | 37 | 9 | 17 |
| Collection | 1.02 | 19 | 25 | 19 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4843 | ndarray (1) | 0.08562 | 5.656 [5.615, 7.410] | failed | ndarray (1) | 0.08562 | 5.656 [5.615, 7.410] |
| strided | small | 0.8445 | ndarray (1) | 0.09275 | 9.105 [9.049, 9.239] | failed | ndarray (1) | 0.09275 | 9.105 [9.049, 9.239] |
| sparse | small | 1.051 | rust-stencil (12) | 0.04497 | 23.373 [23.153, 23.665] | failed | rust-stencil (12) | 0.04497 | 23.373 [23.153, 23.665] |
| particles | small | 1.006 | rust (1) | 0.006997 | 143.812 [45.791, 146.777] | failed | rust (1) | 0.006997 | 143.812 [45.791, 146.777] |
| field | small | 1.058 | rust (1) | 0.006179 | 171.304 [102.780, 172.739] | failed | rust (1) | 0.006179 | 171.304 [102.780, 172.739] |
| graph | small | 0.4721 | rust (1) | 0.0174 | 27.128 [10.349, 33.923] | failed | rust (1) | 0.0174 | 27.128 [10.349, 33.923] |
| contract | small | 0.6128 | rust (1) | 0.01886 | 32.495 [27.550, 33.245] | failed | rust (1) | 0.01886 | 32.495 [27.550, 33.245] |
| checkpoint | small | 4.361 | rust (1) | 2.519 | 1.731 [1.704, 1.856] | failed | rust (1) | 2.519 | 1.731 [1.704, 1.856] |
| map | small | 0.1372 | ndarray (1) | 0.002876 | 47.710 [45.387, 55.492] | failed | ndarray (1) | 0.002876 | 47.710 [45.387, 55.492] |
| stencil | small | 0.3178 | rust (1) | 0.006171 | 51.493 [50.321, 52.930] | failed | rust (1) | 0.006171 | 51.493 [50.321, 52.930] |
| convolution | small | 0.3087 | rust (1) | 0.01023 | 30.192 [27.853, 39.553] | failed | rust (1) | 0.01023 | 30.192 [27.853, 39.553] |
| sum | small | 0.163 | rust (1) | 0.002701 | 60.349 [48.409, 62.306] | failed | rust (1) | 0.002701 | 60.349 [48.409, 62.306] |
| densef32 | small | 0.4892 | faer (12) | 0.03978 | 12.298 [9.612, 12.528] | failed | faer (12) | 0.03978 | 12.298 [9.612, 12.528] |
| batchf64 | small | 0.657 | rust (1) | 0.1301 | 5.050 [5.005, 5.060] | failed | rust (1) | 0.1301 | 5.050 [5.005, 5.060] |
| batchmvf64 | small | 0.5233 | rust (1) | 0.05591 | 9.360 [8.659, 9.666] | failed | rust (1) | 0.05591 | 9.360 [8.659, 9.666] |
| family | small | 0.3677 | rust (1) | 0.03142 | 11.704 [5.868, 13.143] | failed | rust (1) | 0.03142 | 11.704 [5.868, 13.143] |
| add | small | 0.1437 | rust (1) | 0.002755 | 52.159 [46.320, 56.987] | failed | rust (1) | 0.002755 | 52.159 [46.320, 56.987] |
| dot | small | 0.1313 | ndarray (1) | 0.00458 | 28.679 [26.323, 28.735] | failed | ndarray (1) | 0.00458 | 28.679 [26.323, 28.735] |
| norm | small | 0.3604 | rust (1) | 0.004039 | 89.216 [88.836, 99.523] | failed | rust (1) | 0.004039 | 89.216 [88.836, 99.523] |
| complexf64 | small | 0.5351 | faer (12) | 0.08508 | 6.290 [3.617, 6.429] | failed | faer (12) | 0.08508 | 6.290 [3.617, 6.429] |
| transpose | small | 0.506 | transpose (1) | 0.02951 | 17.145 [15.257, 18.802] | failed | transpose (1) | 0.02951 | 17.145 [15.257, 18.802] |
| dense | medium | 24.99 | faer (12) | 21.91 | 1.141 [1.126, 1.158] | failed | faer (12) | 21.91 | 1.141 [1.126, 1.158] |
| strided | medium | 30.43 | gpu (1) | 27.38 | 1.111 [1.103, 1.117] | failed | faer (12) | 28.53 | 1.067 [1.060, 1.070] |
| sparse | medium | 2.48 | fixed (12) | 2.314 | 1.072 [1.069, 1.080] | passed | rust-stencil (12) | 5.079 | 0.488 [0.481, 0.498] |
| particles | medium | 18.85 | rust (1) | 13.21 | 1.427 [1.402, 1.443] | failed | rust (1) | 13.21 | 1.427 [1.402, 1.443] |
| field | medium | 4.006 | ndarray (1) | 1.326 | 3.022 [3.013, 3.031] | failed | ndarray (1) | 1.326 | 3.022 [3.013, 3.031] |
| graph | medium | 0.4375 | fixed (12) | 0.1849 | 2.366 [2.260, 2.499] | failed | rust (1) | 1.194 | 0.366 [0.356, 0.379] |
| contract | medium | 8.204 | faer (12) | 6.526 | 1.257 [1.244, 1.261] | failed | faer (12) | 6.526 | 1.257 [1.244, 1.261] |
| checkpoint | medium | 56.54 | rust (1) | 54.95 | 1.029 [1.028, 1.030] | passed | rust (1) | 54.95 | 1.029 [1.028, 1.030] |
| map | medium | 0.8911 | rust (1) | 0.7431 | 1.199 [1.137, 1.209] | failed | rust (1) | 0.7431 | 1.199 [1.137, 1.209] |
| stencil | medium | 1.465 | ndarray (1) | 1.327 | 1.103 [1.100, 1.119] | unverified | ndarray (1) | 1.327 | 1.103 [1.100, 1.119] |
| convolution | medium | 1.481 | ndarray (1) | 1.373 | 1.079 [1.068, 1.086] | passed | ndarray (1) | 1.373 | 1.079 [1.068, 1.086] |
| sum | medium | 4.513 | ndarray (1) | 4.276 | 1.055 [1.054, 1.058] | passed | ndarray (1) | 4.276 | 1.055 [1.054, 1.058] |
| densef32 | medium | 18.65 | cublas-pinned (1) | 17.73 | 1.052 [1.042, 1.058] | passed | cublas-pinned (1) | 17.73 | 1.052 [1.042, 1.058] |
| batchf64 | medium | 36.92 | fixed (12) | 36.28 | 1.018 [1.015, 1.025] | passed | faer (12) | 155 | 0.238 [0.236, 0.240] |
| batchmvf64 | medium | 29.97 | fixed (12) | 29.59 | 1.013 [1.010, 1.015] | passed | cublas-pinned (1) | 99.85 | 0.300 [0.293, 0.301] |
| family | medium | 19.18 | rust (1) | 16.11 | 1.190 [1.151, 1.198] | failed | rust (1) | 16.11 | 1.190 [1.151, 1.198] |
| add | medium | 2.376 | fixed (12) | 2.081 | 1.142 [1.126, 1.152] | failed | ndarray (1) | 4.386 | 0.542 [0.542, 0.544] |
| dot | medium | 8.021 | ndarray (1) | 7.74 | 1.036 [1.017, 1.039] | passed | ndarray (1) | 7.74 | 1.036 [1.017, 1.039] |
| norm | medium | 8.521 | ndarray (1) | 5.985 | 1.424 [1.420, 1.427] | failed | ndarray (1) | 5.985 | 1.424 [1.420, 1.427] |
| complexf64 | medium | 56.11 | faer (12) | 50.38 | 1.114 [1.109, 1.121] | failed | faer (12) | 50.38 | 1.114 [1.109, 1.121] |
| transpose | medium | 5.209 | ndarray (1) | 4.692 | 1.110 [1.105, 1.115] | failed | ndarray (1) | 4.692 | 1.110 [1.105, 1.115] |
| dense | large | 232.5 | gpu (1) | 232.1 | 1.002 [1.001, 1.002] | passed | faer (12) | 247.2 | 0.941 [0.936, 0.943] |
| strided | large | 233 | gpu (1) | 232.5 | 1.002 [1.002, 1.002] | passed | faer (12) | 253.9 | 0.918 [0.917, 0.918] |
| sparse | large | 7.794 | fixed (12) | 8.012 | 0.973 [0.959, 0.987] | passed | rust-stencil (12) | 13.44 | 0.580 [0.571, 0.588] |
| particles | large | 88.15 | fixed (12) | 86.46 | 1.020 [1.015, 1.027] | passed | rust (1) | 219 | 0.403 [0.401, 0.405] |
| field | large | 10.86 | fixed (12) | 10.2 | 1.064 [1.058, 1.070] | passed | rust (12) | 13.33 | 0.814 [0.809, 0.824] |
| graph | large | 0.4451 | fixed (12) | 0.1849 | 2.408 [2.380, 2.502] | failed | rust (1) | 18.96 | 0.023 [0.023, 0.024] |
| contract | large | 26.16 | fixed (12) | 25.69 | 1.019 [1.015, 1.020] | passed | faer (12) | 49.45 | 0.529 [0.525, 0.533] |
| checkpoint | large | 1678 | fixed (12) | 1679 | 0.999 [0.998, 1.001] | passed | rust (1) | 1732 | 0.969 [0.968, 0.970] |
| map | large | 2.949 | fixed (12) | 2.934 | 1.005 [0.992, 1.022] | passed | rust (12) | 9.132 | 0.323 [0.320, 0.327] |
| stencil | large | 3.991 | fixed (12) | 4.03 | 0.990 [0.878, 0.992] | passed | rust (12) | 13.31 | 0.300 [0.297, 0.302] |
| convolution | large | 4.023 | fixed (12) | 3.987 | 1.009 [0.996, 1.019] | passed | rust (12) | 13.32 | 0.302 [0.301, 0.304] |
| sum | large | 14.81 | gpu (1) | 14.66 | 1.010 [0.999, 1.012] | passed | ndarray (1) | 113.4 | 0.131 [0.129, 0.131] |
| densef32 | large | 63.8 | cublas-pinned (1) | 62.76 | 1.017 [1.012, 1.018] | passed | cublas-pinned (1) | 62.76 | 1.017 [1.012, 1.018] |
| batchf64 | large | 202.1 | faer (12) | 197.9 | 1.021 [1.000, 1.183] | unverified | faer (12) | 197.9 | 1.021 [1.000, 1.179] |
| batchmvf64 | large | 31.61 | cublas-pinned (1) | 30.79 | 1.026 [1.010, 1.030] | passed | cublas-pinned (1) | 30.79 | 1.026 [1.002, 1.030] |
| family | large | 141 | fixed (12) | 141.4 | 0.997 [0.988, 1.014] | passed | rust (1) | 325.1 | 0.434 [0.395, 0.438] |
| add | large | 12.66 | fixed (12) | 12.32 | 1.028 [0.999, 1.058] | passed | ndarray (1) | 127.5 | 0.099 [0.098, 0.101] |
| dot | large | 17.6 | gpu (1) | 17.43 | 1.010 [1.008, 1.013] | passed | cublas-pinned (1) | 19.8 | 0.889 [0.882, 0.931] |
| norm | large | 28.44 | gpu (1) | 28.18 | 1.009 [0.999, 1.068] | passed | cublas-pinned (1) | 120.8 | 0.235 [0.226, 0.246] |
| complexf64 | large | 702.5 | gpu (1) | 702.2 | 1.000 [1.000, 1.000] | passed | faer (12) | 779.8 | 0.901 [0.899, 0.904] |
| transpose | large | 149.2 | fixed (12) | 148.8 | 1.003 [0.989, 1.009] | passed | ndarray (1) | 595 | 0.251 [0.248, 0.252] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.059 [1.028, 1.073] | unverified | 1.205 [1.191, 1.246] | failed |
| strided | small | 1.027 [1.022, 1.056] | unverified | 1.099 [1.069, 1.103] | failed |
| sparse | small | 1.037 [0.996, 1.055] | unverified | 1.198 [1.150, 1.206] | failed |
| particles | small | 1.081 [1.036, 1.138] | unverified | 1.257 [1.163, 1.282] | failed |
| field | small | 1.091 [1.080, 1.101] | failed | 1.454 [1.448, 1.454] | failed |
| graph | small | 1.170 [1.158, 1.226] | failed | 2.244 [2.121, 2.634] | failed |
| contract | small | 1.058 [1.048, 1.069] | unverified | 1.159 [1.148, 1.256] | failed |
| checkpoint | small | 1.010 [1.007, 1.015] | passed | 1.090 [1.082, 1.096] | failed |
| map | small | 1.102 [1.088, 1.107] | failed | 1.171 [1.133, 2.639] | failed |
| stencil | small | 1.080 [1.071, 1.095] | failed | 1.387 [1.321, 1.605] | failed |
| convolution | small | 1.128 [1.088, 1.150] | failed | 1.327 [1.306, 1.363] | failed |
| sum | small | 1.251 [1.247, 1.352] | failed | 1.824 [1.649, 1.885] | failed |
| densef32 | small | 1.056 [1.038, 1.085] | unverified | 1.219 [1.195, 1.242] | failed |
| batchf64 | small | 1.033 [0.898, 1.065] | unverified | 1.214 [1.200, 1.244] | failed |
| batchmvf64 | small | 1.059 [0.797, 1.074] | unverified | 1.219 [1.204, 1.537] | failed |
| family | small | 1.055 [1.032, 1.106] | unverified | 1.284 [1.239, 1.913] | failed |
| add | small | 1.401 [0.525, 1.404] | unverified | 1.706 [1.655, 2.676] | failed |
| dot | small | 1.366 [1.349, 1.373] | failed | 2.656 [1.998, 4.752] | failed |
| norm | small | 0.849 [0.551, 1.063] | unverified | 1.277 [1.266, 1.960] | failed |
| complexf64 | small | 1.050 [1.031, 1.102] | unverified | 1.184 [1.104, 1.258] | failed |
| transpose | small | 0.967 [0.644, 1.087] | unverified | 1.214 [1.167, 1.537] | failed |
| dense | medium | 0.991 [0.971, 1.012] | passed | 1.006 [0.982, 1.020] | unverified |
| strided | medium | 0.991 [0.977, 1.020] | passed | 1.006 [0.992, 1.021] | unverified |
| sparse | medium | 0.955 [0.654, 1.028] | passed | 1.080 [1.075, 1.104] | failed |
| particles | medium | 0.983 [0.966, 1.004] | passed | 1.087 [1.062, 1.135] | failed |
| field | medium | 1.018 [1.017, 1.020] | passed | 1.096 [1.093, 1.100] | failed |
| graph | medium | 1.248 [1.213, 1.290] | failed | 2.357 [2.274, 2.437] | failed |
| contract | medium | 1.001 [0.999, 1.002] | passed | 1.012 [1.011, 1.013] | passed |
| checkpoint | medium | 1.000 [0.998, 1.003] | passed | 1.008 [1.007, 1.010] | passed |
| map | medium | 1.027 [1.020, 1.029] | passed | 1.036 [1.016, 1.520] | unverified |
| stencil | medium | 1.018 [1.011, 1.024] | passed | 1.050 [1.034, 1.070] | failed |
| convolution | medium | 1.018 [1.005, 1.025] | passed | 1.075 [1.070, 1.079] | failed |
| sum | medium | 1.005 [1.004, 1.007] | passed | 1.021 [1.015, 1.174] | unverified |
| densef32 | medium | 1.008 [0.999, 1.043] | passed | 1.010 [0.982, 1.017] | passed |
| batchf64 | medium | 1.004 [0.997, 1.011] | passed | 1.017 [1.013, 1.022] | unverified |
| batchmvf64 | medium | 0.997 [0.994, 1.001] | passed | 1.014 [1.012, 1.016] | passed |
| family | medium | 1.000 [0.982, 1.007] | passed | 1.005 [1.001, 1.007] | passed |
| add | medium | 1.010 [0.999, 1.036] | passed | 1.067 [1.055, 1.079] | failed |
| dot | medium | 1.005 [1.002, 1.007] | passed | 1.013 [1.011, 1.017] | passed |
| norm | medium | 1.001 [1.000, 1.003] | passed | 1.020 [1.016, 1.026] | unverified |
| complexf64 | medium | 0.999 [0.992, 1.004] | passed | 1.006 [0.996, 1.010] | passed |
| transpose | medium | 1.001 [0.894, 1.008] | passed | 1.007 [1.003, 1.147] | unverified |
| dense | large | 0.945 [0.905, 0.986] | passed | 1.045 [0.998, 1.619] | unverified |
| strided | large | 0.996 [0.953, 1.058] | unverified | 1.043 [0.888, 1.098] | unverified |
| sparse | large | 1.025 [0.999, 1.063] | unverified | 0.998 [0.978, 1.020] | passed |
| particles | large | 1.001 [0.999, 1.002] | passed | 1.008 [1.001, 1.012] | passed |
| field | large | 1.002 [0.996, 1.005] | passed | 1.063 [1.056, 1.072] | failed |
| graph | large | 1.220 [1.149, 1.247] | failed | 2.385 [2.355, 2.471] | failed |
| contract | large | 0.997 [0.994, 1.002] | passed | 1.024 [1.020, 1.030] | unverified |
| checkpoint | large | 1.000 [0.999, 1.001] | passed | 1.001 [0.998, 1.002] | passed |
| map | large | 1.016 [0.980, 1.031] | passed | 1.005 [0.997, 1.020] | passed |
| stencil | large | 0.997 [0.983, 1.139] | unverified | 1.019 [0.896, 1.026] | unverified |
| convolution | large | 1.009 [1.001, 1.020] | passed | 1.041 [1.026, 1.087] | failed |
| sum | large | 1.000 [0.996, 1.007] | passed | 1.031 [1.024, 1.035] | failed |
| densef32 | large | 0.997 [0.813, 1.029] | passed | 0.997 [0.846, 1.277] | unverified |
| batchf64 | large | 1.010 [0.988, 1.033] | passed | 1.005 [0.987, 1.023] | unverified |
| batchmvf64 | large | 1.011 [1.003, 1.017] | passed | 1.005 [1.000, 1.019] | passed |
| family | large | 0.998 [0.990, 1.004] | passed | 0.992 [0.986, 1.001] | passed |
| add | large | 0.998 [0.986, 1.034] | passed | 1.010 [0.983, 1.018] | passed |
| dot | large | 1.000 [0.994, 1.008] | passed | 1.019 [1.004, 1.029] | unverified |
| norm | large | 0.991 [0.967, 1.007] | passed | 1.012 [1.011, 1.027] | unverified |
| complexf64 | large | 1.018 [0.894, 1.071] | unverified | 0.916 [0.845, 1.018] | passed |
| transpose | large | 0.995 [0.989, 1.011] | passed | 0.994 [0.987, 1.001] | passed |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 25.952 | 25.644 | 30.866 |
| integrators | 30.552 | 30.430 | 32.479 |
| fields | 529.305 | 460.129 | 964.674 |
| stochastic | 171.450 | 160.550 | 206.620 |
| network | 53.234 | 45.846 | 70.767 |
| discrete | 32.861 | 29.934 | 41.725 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
