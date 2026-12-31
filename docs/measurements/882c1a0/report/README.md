# Wishbone benchmark report

Revision `882c1a038dd391b49c3918853de4611a84123f9c`. CPU and CUDA, up to 12 CPU workers.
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

## Sustained performance for 0.0.1

**Timing outcome — passed.** 21 passed, 0 failed and 0 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 237.11 | faer (12) | 250.63 | 0.9460 [0.9251, 0.9753] | passed |
| strided | 243.03 | faer (12) | 254.27 | 0.9558 [0.9164, 0.9625] | passed |
| sparse | 7.7297 | rust-stencil (12) | 13.441 | 0.5751 [0.5686, 0.5826] | passed |
| particles | 86.698 | rust (1) | 220.33 | 0.3935 [0.3858, 0.4001] | passed |
| field | 10.543 | rust (12) | 13.969 | 0.7547 [0.7524, 0.7563] | passed |
| graph | 0.28074 | rust (1) | 18.873 | 0.0149 [0.0144, 0.0150] | passed |
| contract | 26.249 | faer (12) | 49.709 | 0.5281 [0.5257, 0.5292] | passed |
| checkpoint | 1680.5 | rust (1) | 1731.5 | 0.9706 [0.9689, 0.9854] | passed |
| map | 2.9807 | rust (12) | 9.1813 | 0.3247 [0.3203, 0.3285] | passed |
| stencil | 3.9812 | rust (12) | 13.897 | 0.2865 [0.2832, 0.2877] | passed |
| convolution | 3.9189 | rust (12) | 13.428 | 0.2918 [0.2898, 0.2924] | passed |
| sum | 14.681 | ndarray (1) | 113.36 | 0.1295 [0.1289, 0.1309] | passed |
| densef32 | 63.422 | cublas-pinned (1) | 62.767 | 1.0104 [1.0086, 1.0126] | passed |
| batchf64 | 196.99 | faer (12) | 196 | 1.0051 [0.8717, 1.0326] | passed |
| batchmvf64 | 33.645 | cublas-pinned (1) | 33.651 | 0.9998 [0.9921, 1.0225] | passed |
| family | 141.23 | rust (1) | 324.69 | 0.4350 [0.4326, 0.4368] | passed |
| add | 12.506 | ndarray (1) | 127.58 | 0.0980 [0.0979, 0.0985] | passed |
| dot | 17.413 | cublas-pinned (1) | 19.777 | 0.8805 [0.8315, 0.8823] | passed |
| norm | 28.315 | cublas-reuse (1) | 116.69 | 0.2427 [0.2352, 0.2449] | passed |
| complexf64 | 704.66 | faer (12) | 781.3 | 0.9019 [0.8989, 0.9105] | passed |
| transpose | 150.92 | ndarray (1) | 595.94 | 0.2532 [0.2512, 0.2546] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 28 | 33 | 2 |
| Dispatch | 1.05 | 40 | 8 | 15 |
| Collection | 1.02 | 16 | 30 | 17 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 31 | 30 | 2 |
| Dispatch | 1.05 | 40 | 8 | 15 |
| Collection | 1.02 | 22 | 25 | 16 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4767 | ndarray (1) | 0.08401 | 5.674 [5.585, 7.157] | failed | ndarray (1) | 0.08401 | 5.674 [5.585, 7.157] |
| strided | small | 0.8233 | ndarray (1) | 0.09245 | 8.906 [8.817, 8.960] | failed | ndarray (1) | 0.09245 | 8.906 [8.817, 8.960] |
| sparse | small | 1.062 | rust-stencil (12) | 0.04489 | 23.664 [23.279, 23.843] | failed | rust-stencil (12) | 0.04489 | 23.664 [23.279, 23.843] |
| particles | small | 0.9922 | rust (1) | 0.007128 | 139.190 [40.896, 141.763] | failed | rust (1) | 0.007128 | 139.190 [40.896, 141.763] |
| field | small | 1.031 | rust (1) | 0.006842 | 150.688 [96.351, 155.612] | failed | rust (1) | 0.006842 | 150.688 [96.351, 155.612] |
| graph | small | 0.4638 | rust (1) | 0.01687 | 27.485 [11.248, 27.827] | failed | rust (1) | 0.01687 | 27.485 [11.248, 27.827] |
| contract | small | 0.5754 | rust (1) | 0.02618 | 21.979 [21.903, 22.117] | failed | rust (1) | 0.02618 | 21.979 [21.903, 22.117] |
| checkpoint | small | 4.368 | rust (1) | 2.584 | 1.690 [1.683, 1.695] | failed | rust (1) | 2.584 | 1.690 [1.683, 1.695] |
| map | small | 0.1319 | ndarray (1) | 0.003004 | 43.890 [43.578, 45.706] | failed | ndarray (1) | 0.003004 | 43.890 [43.578, 45.706] |
| stencil | small | 0.3031 | rust (1) | 0.006843 | 44.303 [28.658, 44.424] | failed | rust (1) | 0.006843 | 44.303 [28.658, 44.424] |
| convolution | small | 0.2988 | rust (1) | 0.006854 | 43.595 [42.837, 52.816] | failed | rust (1) | 0.006854 | 43.595 [42.837, 52.816] |
| sum | small | 0.1557 | rust (1) | 0.002747 | 56.691 [44.858, 62.872] | failed | rust (1) | 0.002747 | 56.691 [44.858, 62.872] |
| densef32 | small | 0.4739 | faer (12) | 0.04943 | 9.586 [9.474, 10.751] | failed | faer (12) | 0.04943 | 9.586 [9.474, 10.751] |
| batchf64 | small | 0.645 | rust (1) | 0.1867 | 3.454 [2.813, 3.682] | failed | rust (1) | 0.1867 | 3.454 [2.813, 3.682] |
| batchmvf64 | small | 0.5048 | rust (1) | 0.05979 | 8.443 [8.366, 8.582] | failed | rust (1) | 0.05979 | 8.443 [8.366, 8.582] |
| family | small | 0.38 | rust (1) | 0.03143 | 12.090 [11.753, 14.337] | failed | rust (1) | 0.03143 | 12.090 [11.753, 14.337] |
| add | small | 0.1434 | rust (1) | 0.002858 | 50.180 [42.630, 52.400] | failed | rust (1) | 0.002858 | 50.180 [42.630, 52.400] |
| dot | small | 0.1276 | rust (1) | 0.004806 | 26.550 [24.044, 31.095] | failed | rust (1) | 0.004806 | 26.550 [24.044, 31.095] |
| norm | small | 0.357 | ndarray (1) | 0.003905 | 91.423 [90.826, 91.937] | failed | ndarray (1) | 0.003905 | 91.423 [90.826, 91.937] |
| complexf64 | small | 0.5123 | faer (12) | 0.1596 | 3.210 [3.065, 6.338] | failed | faer (12) | 0.1596 | 3.210 [3.065, 6.338] |
| transpose | small | 0.4928 | transpose (1) | 0.0315 | 15.646 [14.814, 18.024] | failed | transpose (1) | 0.0315 | 15.646 [14.814, 18.024] |
| dense | medium | 25.27 | faer (12) | 21.98 | 1.149 [1.116, 3.359] | failed | faer (12) | 21.98 | 1.149 [1.116, 3.359] |
| strided | medium | 30.31 | gpu (1) | 27.27 | 1.112 [1.101, 1.120] | failed | faer (12) | 28.33 | 1.070 [1.058, 1.086] |
| sparse | medium | 2.465 | fixed (12) | 2.309 | 1.068 [1.062, 1.079] | passed | rust-stencil (12) | 5.076 | 0.486 [0.477, 0.490] |
| particles | medium | 18.76 | rust (1) | 13.02 | 1.440 [1.426, 1.456] | failed | rust (1) | 13.02 | 1.440 [1.426, 1.456] |
| field | medium | 4.006 | ndarray (1) | 1.332 | 3.007 [2.914, 3.024] | failed | ndarray (1) | 1.332 | 3.007 [2.914, 3.024] |
| graph | medium | 0.4443 | fixed (12) | 0.1722 | 2.580 [2.506, 2.590] | failed | rust (1) | 1.191 | 0.373 [0.257, 0.381] |
| contract | medium | 8.15 | faer (12) | 6.546 | 1.245 [1.234, 1.250] | failed | faer (12) | 6.546 | 1.245 [1.234, 1.250] |
| checkpoint | medium | 56.72 | rust (1) | 54.98 | 1.032 [1.029, 1.033] | passed | rust (1) | 54.98 | 1.032 [1.029, 1.033] |
| map | medium | 0.8826 | rust (1) | 0.7377 | 1.196 [1.191, 1.203] | failed | rust (1) | 0.7377 | 1.196 [1.191, 1.203] |
| stencil | medium | 1.472 | ndarray (1) | 1.325 | 1.112 [1.108, 1.125] | failed | ndarray (1) | 1.325 | 1.112 [1.108, 1.125] |
| convolution | medium | 1.478 | ndarray (1) | 1.385 | 1.068 [1.062, 1.071] | passed | ndarray (1) | 1.385 | 1.068 [1.062, 1.071] |
| sum | medium | 4.504 | ndarray (1) | 4.274 | 1.054 [1.051, 1.056] | passed | ndarray (1) | 4.274 | 1.054 [1.051, 1.056] |
| densef32 | medium | 18.6 | cublas-pinned (1) | 17.66 | 1.053 [1.049, 1.054] | passed | cublas-pinned (1) | 17.66 | 1.053 [1.049, 1.054] |
| batchf64 | medium | 37.17 | fixed (12) | 36.24 | 1.026 [1.022, 1.029] | passed | faer (12) | 155.3 | 0.239 [0.238, 0.241] |
| batchmvf64 | medium | 29.93 | fixed (12) | 29.73 | 1.007 [0.998, 1.015] | passed | cublas-pinned (1) | 100.1 | 0.299 [0.292, 0.300] |
| family | medium | 19.47 | rust (1) | 16.17 | 1.204 [1.197, 1.230] | failed | rust (1) | 16.17 | 1.204 [1.197, 1.230] |
| add | medium | 2.298 | fixed (12) | 2.067 | 1.112 [1.097, 1.142] | unverified | ndarray (1) | 4.383 | 0.524 [0.518, 0.536] |
| dot | medium | 7.985 | ndarray (1) | 7.768 | 1.028 [1.020, 1.033] | passed | ndarray (1) | 7.768 | 1.028 [1.020, 1.033] |
| norm | medium | 8.513 | ndarray (1) | 6.009 | 1.417 [1.413, 1.423] | failed | ndarray (1) | 6.009 | 1.417 [1.413, 1.423] |
| complexf64 | medium | 56.15 | faer (12) | 50.79 | 1.106 [1.096, 1.118] | unverified | faer (12) | 50.79 | 1.106 [1.096, 1.118] |
| transpose | medium | 5.237 | ndarray (1) | 4.703 | 1.114 [1.106, 1.119] | failed | ndarray (1) | 4.703 | 1.114 [1.106, 1.119] |
| dense | large | 232.3 | gpu (1) | 232 | 1.001 [0.953, 1.002] | passed | faer (12) | 250.6 | 0.927 [0.925, 0.928] |
| strided | large | 232.8 | gpu (1) | 232.2 | 1.002 [1.001, 1.034] | passed | faer (12) | 254.3 | 0.916 [0.915, 0.942] |
| sparse | large | 7.879 | fixed (12) | 7.714 | 1.021 [0.998, 1.049] | passed | rust-stencil (12) | 13.44 | 0.586 [0.581, 0.596] |
| particles | large | 87.08 | fixed (12) | 86.45 | 1.007 [1.005, 1.009] | passed | rust (1) | 220.3 | 0.395 [0.388, 0.402] |
| field | large | 10.9 | fixed (12) | 10.3 | 1.058 [1.049, 1.066] | passed | rust (12) | 13.97 | 0.780 [0.777, 0.786] |
| graph | large | 0.4368 | fixed (12) | 0.1817 | 2.404 [2.338, 2.550] | failed | rust (1) | 18.87 | 0.023 [0.022, 0.023] |
| contract | large | 26.24 | fixed (12) | 25.85 | 1.015 [0.890, 1.023] | passed | faer (12) | 49.71 | 0.528 [0.523, 0.529] |
| checkpoint | large | 1679 | fixed (12) | 1680 | 0.999 [0.998, 1.000] | passed | rust (1) | 1731 | 0.969 [0.968, 0.971] |
| map | large | 2.921 | fixed (12) | 2.88 | 1.014 [0.996, 1.041] | passed | rust (12) | 9.181 | 0.318 [0.315, 0.324] |
| stencil | large | 3.965 | fixed (12) | 4.003 | 0.990 [0.985, 0.999] | passed | rust (12) | 13.9 | 0.285 [0.284, 0.286] |
| convolution | large | 3.978 | fixed (12) | 3.963 | 1.004 [0.991, 1.011] | passed | rust (12) | 13.43 | 0.296 [0.295, 0.297] |
| sum | large | 14.73 | gpu (1) | 14.58 | 1.010 [1.003, 1.017] | passed | ndarray (1) | 113.4 | 0.130 [0.130, 0.130] |
| densef32 | large | 63.53 | cublas-pinned (1) | 62.77 | 1.012 [1.010, 1.014] | passed | cublas-pinned (1) | 62.77 | 1.012 [1.010, 1.014] |
| batchf64 | large | 200.1 | faer (12) | 196 | 1.021 [0.970, 1.061] | passed | faer (12) | 196 | 1.021 [0.862, 1.061] |
| batchmvf64 | large | 33.62 | cublas-pinned (1) | 33.65 | 0.999 [0.963, 1.042] | passed | cublas-pinned (1) | 33.65 | 0.999 [0.962, 1.042] |
| family | large | 140 | fixed (12) | 142.5 | 0.982 [0.893, 0.997] | passed | rust (1) | 324.7 | 0.431 [0.429, 0.433] |
| add | large | 12.62 | fixed (12) | 12.48 | 1.012 [0.982, 1.044] | passed | ndarray (1) | 127.6 | 0.099 [0.098, 0.102] |
| dot | large | 17.47 | gpu (1) | 17.24 | 1.013 [1.008, 1.015] | passed | cublas-pinned (1) | 19.78 | 0.883 [0.881, 0.885] |
| norm | large | 28.37 | gpu (1) | 28.25 | 1.004 [0.955, 1.068] | passed | cublas-reuse (1) | 116.7 | 0.243 [0.235, 0.246] |
| complexf64 | large | 703.2 | gpu (1) | 702.3 | 1.001 [1.000, 1.002] | passed | faer (12) | 781.3 | 0.900 [0.899, 0.903] |
| transpose | large | 149.4 | fixed (12) | 149.3 | 1.001 [0.994, 1.003] | passed | ndarray (1) | 595.9 | 0.251 [0.249, 0.251] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.032 [1.025, 1.040] | passed | 1.243 [1.222, 1.279] | failed |
| strided | small | 1.006 [0.919, 1.032] | passed | 1.116 [1.106, 1.121] | failed |
| sparse | small | 1.048 [1.030, 1.066] | unverified | 1.164 [1.156, 1.177] | failed |
| particles | small | 1.091 [1.071, 1.108] | failed | 1.272 [1.251, 1.296] | failed |
| field | small | 1.067 [1.061, 1.076] | failed | 1.456 [1.438, 1.467] | failed |
| graph | small | 1.145 [1.138, 1.154] | failed | 2.402 [2.366, 3.295] | failed |
| contract | small | 1.036 [1.019, 1.063] | unverified | 1.158 [1.147, 1.173] | failed |
| checkpoint | small | 1.010 [0.996, 1.017] | passed | 1.084 [1.080, 1.087] | failed |
| map | small | 1.160 [1.145, 1.171] | failed | 1.100 [1.070, 1.117] | failed |
| stencil | small | 1.058 [1.043, 1.085] | unverified | 1.308 [1.286, 1.585] | failed |
| convolution | small | 1.033 [1.002, 1.090] | unverified | 1.492 [1.402, 1.942] | failed |
| sum | small | 1.214 [1.212, 1.218] | failed | 1.822 [1.819, 1.830] | failed |
| densef32 | small | 1.051 [1.040, 1.058] | unverified | 1.226 [1.211, 1.728] | failed |
| batchf64 | small | 1.036 [0.846, 1.051] | unverified | 1.195 [1.183, 1.210] | failed |
| batchmvf64 | small | 1.028 [0.737, 1.042] | passed | 1.208 [1.196, 1.220] | failed |
| family | small | 0.834 [0.542, 1.051] | unverified | 1.224 [1.191, 1.241] | failed |
| add | small | 1.294 [0.511, 1.301] | unverified | 2.026 [1.697, 2.979] | failed |
| dot | small | 1.346 [1.330, 1.388] | failed | 2.056 [2.024, 2.065] | failed |
| norm | small | 1.045 [0.612, 1.052] | unverified | 1.270 [1.265, 1.273] | failed |
| complexf64 | small | 1.022 [0.808, 1.039] | passed | 1.170 [1.152, 1.429] | failed |
| transpose | small | 1.063 [0.721, 1.090] | unverified | 1.182 [1.155, 1.206] | failed |
| dense | medium | 1.008 [0.992, 1.019] | passed | 1.001 [0.992, 1.029] | unverified |
| strided | medium | 0.998 [0.991, 1.014] | passed | 1.002 [0.981, 1.016] | passed |
| sparse | medium | 0.912 [0.657, 1.026] | passed | 1.217 [1.082, 1.818] | failed |
| particles | medium | 1.006 [1.001, 1.012] | passed | 1.050 [1.041, 1.063] | failed |
| field | medium | 1.013 [1.008, 1.017] | passed | 1.102 [1.098, 1.108] | failed |
| graph | medium | 1.177 [1.170, 1.199] | failed | 2.596 [2.445, 2.647] | failed |
| contract | medium | 1.004 [1.003, 1.005] | passed | 1.011 [1.008, 1.012] | passed |
| checkpoint | medium | 1.002 [0.999, 1.004] | passed | 1.007 [1.006, 1.009] | passed |
| map | medium | 1.030 [1.025, 1.032] | passed | 1.044 [1.013, 1.393] | unverified |
| stencil | medium | 1.029 [1.007, 1.039] | passed | 1.036 [1.029, 1.055] | failed |
| convolution | medium | 1.024 [1.016, 1.032] | passed | 1.055 [1.048, 1.061] | failed |
| sum | medium | 1.007 [1.006, 1.010] | passed | 1.018 [1.015, 1.039] | unverified |
| densef32 | medium | 1.003 [0.996, 1.021] | passed | 1.010 [0.992, 1.013] | passed |
| batchf64 | medium | 0.995 [0.989, 1.003] | passed | 1.021 [1.018, 1.028] | unverified |
| batchmvf64 | medium | 1.001 [0.998, 1.006] | passed | 1.015 [1.010, 1.020] | unverified |
| family | medium | 0.998 [0.994, 1.006] | passed | 0.995 [0.992, 0.999] | passed |
| add | medium | 0.997 [0.990, 1.008] | passed | 1.022 [0.986, 1.040] | unverified |
| dot | medium | 0.999 [0.981, 1.003] | passed | 1.007 [1.005, 1.010] | passed |
| norm | medium | 1.002 [0.997, 1.003] | passed | 1.042 [1.023, 1.048] | failed |
| complexf64 | medium | 1.013 [0.990, 1.876] | unverified | 0.989 [0.534, 1.008] | passed |
| transpose | medium | 1.002 [0.998, 1.007] | passed | 1.003 [1.001, 1.006] | passed |
| dense | large | 0.897 [0.809, 0.986] | passed | 1.004 [0.860, 1.027] | unverified |
| strided | large | 0.946 [0.880, 1.323] | unverified | 1.179 [0.818, 1.926] | unverified |
| sparse | large | 1.013 [0.998, 1.023] | passed | 1.008 [0.996, 1.020] | passed |
| particles | large | 1.006 [1.002, 1.008] | passed | 1.003 [1.002, 1.006] | passed |
| field | large | 1.008 [0.996, 1.018] | passed | 1.040 [1.031, 1.048] | failed |
| graph | large | 1.178 [1.109, 1.220] | failed | 2.531 [2.440, 2.578] | failed |
| contract | large | 1.004 [0.996, 1.143] | unverified | 1.015 [0.893, 1.021] | unverified |
| checkpoint | large | 1.001 [1.001, 1.003] | passed | 0.998 [0.997, 0.999] | passed |
| map | large | 1.001 [0.989, 1.012] | passed | 1.009 [1.003, 1.024] | unverified |
| stencil | large | 1.003 [0.979, 1.012] | passed | 1.011 [1.005, 1.018] | passed |
| convolution | large | 1.001 [0.993, 1.011] | passed | 1.017 [1.002, 1.027] | unverified |
| sum | large | 1.003 [0.997, 1.007] | passed | 1.015 [1.009, 1.026] | unverified |
| densef32 | large | 1.001 [0.867, 1.050] | unverified | 0.991 [0.868, 1.141] | unverified |
| batchf64 | large | 1.009 [0.965, 1.047] | passed | 1.015 [0.980, 1.058] | unverified |
| batchmvf64 | large | 0.986 [0.943, 1.048] | passed | 1.102 [0.998, 1.323] | unverified |
| family | large | 1.013 [0.996, 1.127] | unverified | 0.982 [0.884, 1.000] | passed |
| add | large | 1.000 [0.991, 1.008] | passed | 1.001 [0.973, 1.042] | unverified |
| dot | large | 1.001 [1.000, 1.018] | passed | 1.005 [0.977, 1.007] | passed |
| norm | large | 1.001 [0.985, 1.031] | passed | 0.990 [0.946, 1.003] | passed |
| complexf64 | large | 0.961 [0.947, 1.010] | passed | 1.000 [0.863, 1.105] | unverified |
| transpose | large | 0.998 [0.997, 1.011] | passed | 1.002 [0.993, 1.006] | passed |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
