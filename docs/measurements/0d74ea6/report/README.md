# Wishbone benchmark report

Revision `0d74ea6a67fc93cede3eb5b92b62335c604b2ac4`. CPU and CUDA, up to 12 CPU workers.
174 correctness checks, 2940 timed processes and 172 separate diagnostic processes.

## API coverage

The [catalog ledger](catalog.csv) covers 2,491 entries. 890 of 890 executable entries passed in 472 [checked scenarios](scenarios.csv). Rustdoc verified the other 1,601 declarations, including fields, associated types and trait implementation headers.

| API | Entries | Checked | Timed |
| --- | ---: | ---: | ---: |
| Methods | 688 | 688 | 688 |
| Functions | 10 | 10 | 10 |
| Macros | 2 | 2 | 2 |
| Constructors and markers | 136 | 136 | 136 |
| Constants | 54 | 54 | 54 |

Each scenario time in nanoseconds includes its local setup and assertions. Shared scenarios have one timing for the whole sequence. After a warmup, 11 repetitions give the median and median absolute deviation. Each runtime installation runs once in a fresh process. Declarations have no call latency.

## Matched workloads

Each workload time is a median in µs per completed recurring step. Each profile has four fresh processes with 11 samples each. See [profiles](profiles.csv) for setup, cold first use, throughput, memory and transfers. The [sample distribution](spread.csv) shows percentiles, median absolute deviation and individual block medians.

## Sustained performance

**Timing outcome — passed.** 21 passed, 0 failed and 0 unverified.

Each large workload uses automatic placement with critical-only summaries. The entire interval must be at or below 1.10 times the fastest eligible independent implementation. Decisions use unrounded endpoints.

| Workload | Automatic (µs) | Independent reference (workers) | Reference (µs) | Ratio [interval] | Outcome |
| --- | ---: | --- | ---: | ---: | --- |
| dense | 243.39 | faer (12) | 247.8 | 0.9822 [0.9360, 0.9866] | passed |
| strided | 244.29 | faer (12) | 253.23 | 0.9647 [0.9187, 0.9673] | passed |
| sparse | 8.1979 | rust-stencil (12) | 13.478 | 0.6083 [0.5910, 0.6256] | passed |
| particles | 88.641 | rust (1) | 218.26 | 0.4061 [0.4027, 0.4081] | passed |
| field | 10.569 | rust (12) | 13.217 | 0.7996 [0.7948, 0.8073] | passed |
| graph | 0.28427 | rust (1) | 19.042 | 0.0149 [0.0146, 0.0152] | passed |
| contract | 27.163 | faer (12) | 49.82 | 0.5452 [0.5400, 0.5520] | passed |
| checkpoint | 1676.9 | rust (1) | 1731.6 | 0.9684 [0.9679, 0.9690] | passed |
| map | 2.9989 | rust (12) | 9.1136 | 0.3291 [0.3227, 0.3378] | passed |
| stencil | 3.9736 | rust (12) | 13.225 | 0.3005 [0.2994, 0.3017] | passed |
| convolution | 3.9099 | rust (12) | 13.405 | 0.2917 [0.2908, 0.2931] | passed |
| sum | 14.868 | ndarray (1) | 113.38 | 0.1311 [0.1297, 0.1323] | passed |
| densef32 | 63.699 | cublas-pinned (1) | 62.844 | 1.0136 [1.0104, 1.0141] | passed |
| batchf64 | 201.73 | faer (12) | 196.75 | 1.0253 [0.9915, 1.0591] | passed |
| batchmvf64 | 31.479 | cublas-pinned (1) | 30.748 | 1.0238 [0.9988, 1.0284] | passed |
| family | 142.01 | rust (1) | 326.28 | 0.4352 [0.4316, 0.4377] | passed |
| add | 12.441 | rust (1) | 127.34 | 0.0977 [0.0968, 0.0982] | passed |
| dot | 17.581 | cublas-pinned (1) | 19.977 | 0.8801 [0.8218, 0.8862] | passed |
| norm | 28.401 | cublas-pinned (1) | 116.16 | 0.2445 [0.2375, 0.2454] | passed |
| complexf64 | 702.57 | faer (12) | 778.56 | 0.9024 [0.9020, 0.9299] | passed |
| transpose | 150.46 | ndarray (1) | 593.48 | 0.2535 [0.2510, 0.2547] | passed |

## Optimization targets

| Criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 26 | 33 | 4 |
| Dispatch | 1.05 | 43 | 8 | 12 |
| Collection | 1.02 | 15 | 35 | 13 |

The table above keeps full operation summaries for comparison with earlier runs. The shipping default records critical requests only. Both use the same fixed references and limits. See [critical-only ratios](critical.csv) and [paired differences in ns](paired.csv).

The caller used CPU 0.

| Default criterion | Maximum ratio | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Overall | 1.10 | 28 | 32 | 3 |
| Dispatch | 1.05 | 43 | 8 | 12 |
| Collection | 1.02 | 19 | 27 | 17 |

The workload table below uses full operation summaries.

Overall compares automatic execution with summary collection against the fastest eligible fixed implementation, including fixed Wishbone. The independent column excludes Wishbone. A ratio below one favors automatic execution. Dispatch compares fixed CPU with the checked direct path. Collection compares fixed CPU with and without summary statistics.

Intervals use the 2.5th and 97.5th percentiles across all 256 ordered resamples of four complete blocks. Each resample selects the fastest reference again. A pass requires the entire interval at or below the limit. A failure requires the entire interval above it. Different fixed plans leave overhead unverified.

These results apply only to the selected profiles. Release qualification also requires correctness, resource and stability evidence.

## Recurring performance

| Case | Size | Automatic | Fastest fixed (workers) | Fixed | Overall [interval] | Outcome | Independent (workers) | Independent time | Ratio to independent [interval] |
| --- | --- | ---: | --- | ---: | --- | --- | --- | ---: | ---: |
| dense | small | 0.4936 | ndarray (1) | 0.08525 | 5.790 [5.672, 7.449] | failed | ndarray (1) | 0.08525 | 5.790 [5.672, 7.449] |
| strided | small | 0.8372 | ndarray (1) | 0.09276 | 9.025 [8.907, 9.043] | failed | ndarray (1) | 0.09276 | 9.025 [8.907, 9.043] |
| sparse | small | 1.047 | rust-stencil (12) | 0.0464 | 22.566 [22.089, 22.898] | failed | rust-stencil (12) | 0.0464 | 22.566 [22.089, 22.898] |
| particles | small | 1.009 | rust (1) | 0.006961 | 144.916 [142.797, 145.722] | failed | rust (1) | 0.006961 | 144.916 [142.797, 145.722] |
| field | small | 1.053 | rust (1) | 0.007182 | 146.635 [96.374, 178.666] | failed | rust (1) | 0.007182 | 146.635 [96.374, 178.666] |
| graph | small | 0.4708 | rust (1) | 0.0171 | 27.534 [27.318, 28.003] | failed | rust (1) | 0.0171 | 27.534 [27.318, 28.003] |
| contract | small | 0.6093 | rust (1) | 0.02628 | 23.183 [14.716, 24.204] | failed | rust (1) | 0.02628 | 23.183 [14.716, 24.204] |
| checkpoint | small | 4.315 | rust (1) | 2.517 | 1.714 [1.704, 1.723] | failed | rust (1) | 2.517 | 1.714 [1.704, 1.723] |
| map | small | 0.1369 | ndarray (1) | 0.002985 | 45.860 [45.729, 48.033] | failed | ndarray (1) | 0.002985 | 45.860 [45.729, 48.033] |
| stencil | small | 0.3193 | rust (1) | 0.007067 | 45.181 [44.940, 45.614] | failed | rust (1) | 0.007067 | 45.181 [44.940, 45.614] |
| convolution | small | 0.3069 | rust (1) | 0.007982 | 38.451 [23.562, 39.599] | failed | rust (1) | 0.007982 | 38.451 [23.562, 39.599] |
| sum | small | 0.1636 | rust (1) | 0.002612 | 62.611 [49.897, 66.089] | failed | rust (1) | 0.002612 | 62.611 [49.897, 66.089] |
| densef32 | small | 0.4775 | ndarray (1) | 0.05003 | 9.543 [9.511, 11.968] | failed | ndarray (1) | 0.05003 | 9.543 [9.511, 11.968] |
| batchf64 | small | 0.6521 | rust (1) | 0.1303 | 5.006 [2.289, 5.032] | failed | rust (1) | 0.1303 | 5.006 [2.289, 5.032] |
| batchmvf64 | small | 0.5184 | rust (1) | 0.05575 | 9.298 [9.180, 9.728] | failed | rust (1) | 0.05575 | 9.298 [9.180, 9.728] |
| family | small | 0.3679 | rust (1) | 0.0299 | 12.304 [11.418, 13.953] | failed | rust (1) | 0.0299 | 12.304 [11.418, 13.953] |
| add | small | 0.144 | rust (1) | 0.002842 | 50.663 [46.062, 52.288] | failed | rust (1) | 0.002842 | 50.663 [46.062, 52.288] |
| dot | small | 0.133 | rust (1) | 0.005006 | 26.571 [18.816, 32.882] | failed | rust (1) | 0.005006 | 26.571 [18.816, 32.882] |
| norm | small | 0.357 | ndarray (1) | 0.003898 | 91.589 [91.428, 91.814] | failed | ndarray (1) | 0.003898 | 91.589 [91.428, 91.814] |
| complexf64 | small | 0.5321 | faer (12) | 0.08412 | 6.325 [3.227, 6.370] | failed | faer (12) | 0.08412 | 6.325 [3.227, 6.370] |
| transpose | small | 0.5087 | transpose (1) | 0.02763 | 18.411 [17.607, 18.457] | failed | transpose (1) | 0.02763 | 18.411 [17.607, 18.457] |
| dense | medium | 24.56 | faer (12) | 21.67 | 1.134 [1.098, 1.148] | unverified | faer (12) | 21.67 | 1.134 [1.098, 1.148] |
| strided | medium | 30.57 | gpu (1) | 27.33 | 1.119 [1.109, 1.127] | failed | faer (12) | 28.23 | 1.083 [1.073, 1.097] |
| sparse | medium | 2.477 | fixed (12) | 2.304 | 1.075 [1.073, 1.083] | passed | rust-stencil (12) | 5.124 | 0.483 [0.481, 0.486] |
| particles | medium | 18.68 | rust (1) | 13 | 1.437 [1.424, 1.453] | failed | rust (1) | 13 | 1.437 [1.424, 1.453] |
| field | medium | 4.011 | ndarray (1) | 1.292 | 3.104 [3.093, 3.118] | failed | ndarray (1) | 1.292 | 3.104 [3.093, 3.118] |
| graph | medium | 0.4385 | fixed (12) | 0.1763 | 2.487 [2.052, 2.555] | failed | rust (1) | 1.194 | 0.367 [0.335, 0.374] |
| contract | medium | 8.198 | faer (12) | 6.545 | 1.253 [1.243, 1.257] | failed | faer (12) | 6.545 | 1.253 [1.243, 1.257] |
| checkpoint | medium | 56.6 | rust (1) | 54.98 | 1.029 [1.026, 1.033] | passed | rust (1) | 54.98 | 1.029 [1.026, 1.033] |
| map | medium | 0.8922 | ndarray (1) | 0.734 | 1.215 [1.210, 1.219] | failed | ndarray (1) | 0.734 | 1.215 [1.210, 1.219] |
| stencil | medium | 1.46 | ndarray (1) | 1.292 | 1.130 [1.125, 1.140] | failed | ndarray (1) | 1.292 | 1.130 [1.125, 1.140] |
| convolution | medium | 1.481 | ndarray (1) | 1.349 | 1.098 [1.076, 1.113] | unverified | ndarray (1) | 1.349 | 1.098 [1.076, 1.113] |
| sum | medium | 4.505 | ndarray (1) | 4.277 | 1.053 [1.052, 1.055] | passed | ndarray (1) | 4.277 | 1.053 [1.052, 1.055] |
| densef32 | medium | 18.73 | cublas-pinned (1) | 17.73 | 1.057 [1.049, 1.063] | passed | cublas-pinned (1) | 17.73 | 1.057 [1.049, 1.063] |
| batchf64 | medium | 36.86 | fixed (12) | 36.05 | 1.022 [1.018, 1.028] | passed | faer (12) | 156.8 | 0.235 [0.234, 0.237] |
| batchmvf64 | medium | 29.96 | fixed (12) | 29.71 | 1.008 [1.003, 1.017] | passed | cublas-pinned (1) | 100.4 | 0.298 [0.290, 0.302] |
| family | medium | 19.42 | rust (1) | 15.93 | 1.219 [1.192, 1.232] | failed | rust (1) | 15.93 | 1.219 [1.192, 1.232] |
| add | medium | 2.393 | fixed (12) | 2.031 | 1.178 [1.165, 3.761] | failed | ndarray (1) | 4.378 | 0.547 [0.536, 1.796] |
| dot | medium | 8.023 | ndarray (1) | 7.732 | 1.038 [1.035, 1.039] | passed | ndarray (1) | 7.732 | 1.038 [1.035, 1.039] |
| norm | medium | 8.511 | ndarray (1) | 6.01 | 1.416 [1.409, 1.418] | failed | ndarray (1) | 6.01 | 1.416 [1.409, 1.418] |
| complexf64 | medium | 56.07 | faer (12) | 50.83 | 1.103 [1.096, 1.113] | unverified | faer (12) | 50.83 | 1.103 [1.096, 1.113] |
| transpose | medium | 5.218 | ndarray (1) | 4.689 | 1.113 [1.112, 1.114] | failed | ndarray (1) | 4.689 | 1.113 [1.112, 1.114] |
| dense | large | 232.4 | gpu (1) | 232.1 | 1.001 [1.001, 1.002] | passed | faer (12) | 247.8 | 0.938 [0.935, 0.940] |
| strided | large | 232.7 | gpu (1) | 232.4 | 1.001 [1.001, 1.003] | passed | faer (12) | 253.2 | 0.919 [0.917, 0.921] |
| sparse | large | 8.102 | fixed (12) | 8.064 | 1.005 [0.993, 2.203] | unverified | rust-stencil (12) | 13.48 | 0.601 [0.590, 1.338] |
| particles | large | 88.65 | fixed (12) | 86.37 | 1.026 [1.015, 1.034] | passed | rust (1) | 218.3 | 0.406 [0.399, 0.409] |
| field | large | 10.94 | fixed (12) | 10.25 | 1.068 [1.058, 1.072] | passed | rust (12) | 13.22 | 0.828 [0.824, 0.831] |
| graph | large | 0.4426 | fixed (12) | 0.1854 | 2.387 [2.082, 2.506] | failed | rust (1) | 19.04 | 0.023 [0.023, 0.023] |
| contract | large | 27.17 | fixed (12) | 26.38 | 1.030 [1.025, 1.036] | passed | faer (12) | 49.82 | 0.545 [0.543, 0.550] |
| checkpoint | large | 1679 | fixed (12) | 1678 | 1.000 [1.000, 1.002] | passed | rust (1) | 1732 | 0.970 [0.969, 0.970] |
| map | large | 2.938 | fixed (12) | 2.902 | 1.013 [1.000, 1.026] | passed | rust (12) | 9.114 | 0.322 [0.320, 0.327] |
| stencil | large | 4.007 | fixed (12) | 4.051 | 0.989 [0.973, 1.013] | passed | rust (12) | 13.23 | 0.303 [0.298, 0.308] |
| convolution | large | 3.921 | fixed (12) | 4.018 | 0.976 [0.965, 0.998] | passed | rust (12) | 13.41 | 0.293 [0.291, 0.294] |
| sum | large | 14.87 | gpu (1) | 14.71 | 1.011 [0.998, 1.017] | passed | ndarray (1) | 113.4 | 0.131 [0.131, 0.132] |
| densef32 | large | 63.81 | cublas-pinned (1) | 62.84 | 1.015 [1.013, 1.016] | passed | cublas-pinned (1) | 62.84 | 1.015 [1.013, 1.016] |
| batchf64 | large | 203.7 | faer (12) | 196.8 | 1.035 [0.997, 1.078] | passed | faer (12) | 196.8 | 1.035 [0.997, 1.078] |
| batchmvf64 | large | 31.57 | cublas-pinned (1) | 30.75 | 1.027 [1.010, 1.041] | passed | cublas-pinned (1) | 30.75 | 1.027 [1.007, 1.041] |
| family | large | 139.7 | fixed (12) | 140.6 | 0.994 [0.987, 1.001] | passed | rust (1) | 326.3 | 0.428 [0.427, 0.429] |
| add | large | 12.54 | fixed (12) | 12.37 | 1.014 [1.004, 1.019] | passed | rust (1) | 127.3 | 0.098 [0.098, 0.099] |
| dot | large | 17.68 | gpu (1) | 17.34 | 1.019 [1.011, 1.021] | passed | cublas-pinned (1) | 19.98 | 0.885 [0.877, 0.887] |
| norm | large | 28.44 | gpu (1) | 28.2 | 1.009 [0.999, 1.074] | passed | cublas-pinned (1) | 116.2 | 0.245 [0.237, 0.246] |
| complexf64 | large | 702.6 | gpu (1) | 702.4 | 1.000 [1.000, 1.001] | passed | faer (12) | 778.6 | 0.902 [0.902, 0.903] |
| transpose | large | 150.7 | fixed (12) | 150.1 | 1.004 [1.000, 1.006] | passed | ndarray (1) | 593.5 | 0.254 [0.252, 0.254] |

## Overhead

| Case | Size | Dispatch [interval] | Outcome | Collection [interval] | Outcome |
| --- | --- | --- | --- | --- | --- |
| dense | small | 1.032 [0.990, 1.043] | passed | 1.212 [1.185, 1.237] | failed |
| strided | small | 1.024 [0.986, 1.030] | passed | 1.105 [1.100, 1.110] | failed |
| sparse | small | 1.042 [1.024, 1.065] | unverified | 1.161 [1.130, 1.179] | failed |
| particles | small | 1.096 [0.919, 1.113] | unverified | 1.254 [1.235, 1.260] | failed |
| field | small | 1.094 [1.081, 1.110] | failed | 1.453 [1.423, 1.481] | failed |
| graph | small | 1.204 [1.169, 1.255] | failed | 2.299 [2.185, 2.921] | failed |
| contract | small | 1.042 [1.029, 1.063] | unverified | 1.148 [1.107, 1.190] | failed |
| checkpoint | small | 1.019 [1.013, 1.054] | unverified | 1.087 [1.056, 1.094] | failed |
| map | small | 1.121 [1.117, 1.127] | failed | 1.093 [1.084, 2.034] | failed |
| stencil | small | 1.105 [1.089, 1.144] | failed | 1.369 [1.273, 2.257] | failed |
| convolution | small | 1.072 [1.044, 1.089] | unverified | 1.327 [1.298, 1.373] | failed |
| sum | small | 1.225 [1.224, 1.393] | failed | 2.889 [1.593, 4.695] | failed |
| densef32 | small | 1.040 [1.023, 1.058] | unverified | 1.228 [1.170, 1.795] | failed |
| batchf64 | small | 1.016 [0.964, 1.048] | passed | 1.244 [1.228, 1.266] | failed |
| batchmvf64 | small | 1.043 [0.747, 1.059] | unverified | 1.202 [1.180, 1.238] | failed |
| family | small | 0.844 [0.554, 1.015] | passed | 1.268 [1.255, 1.402] | failed |
| add | small | 0.734 [0.507, 1.367] | unverified | 1.666 [1.616, 3.719] | failed |
| dot | small | 1.278 [1.161, 1.348] | failed | 2.011 [1.996, 3.359] | failed |
| norm | small | 0.914 [0.551, 1.045] | passed | 1.274 [1.270, 1.286] | failed |
| complexf64 | small | 0.993 [0.684, 1.037] | passed | 1.183 [1.169, 1.200] | failed |
| transpose | small | 1.042 [0.765, 1.064] | unverified | 1.206 [1.188, 1.279] | failed |
| dense | medium | 1.018 [0.995, 1.032] | passed | 0.994 [0.980, 1.020] | unverified |
| strided | medium | 0.999 [0.982, 1.012] | passed | 1.001 [0.991, 1.026] | unverified |
| sparse | medium | 0.998 [0.806, 1.021] | passed | 1.093 [1.085, 1.526] | failed |
| particles | medium | 1.008 [0.995, 1.017] | passed | 1.053 [1.044, 1.064] | failed |
| field | medium | 1.014 [1.010, 1.017] | passed | 1.105 [1.101, 1.113] | failed |
| graph | medium | 1.193 [1.185, 1.434] | failed | 2.467 [2.047, 2.501] | failed |
| contract | medium | 1.005 [1.001, 1.006] | passed | 1.008 [1.006, 1.011] | passed |
| checkpoint | medium | 1.001 [0.998, 1.011] | passed | 1.009 [1.000, 1.010] | passed |
| map | medium | 1.031 [1.028, 1.034] | passed | 1.019 [1.009, 1.360] | unverified |
| stencil | medium | 1.019 [1.015, 1.023] | passed | 1.042 [1.037, 1.072] | failed |
| convolution | medium | 1.014 [1.012, 1.017] | passed | 1.077 [1.073, 1.083] | failed |
| sum | medium | 1.005 [1.004, 1.008] | passed | 1.025 [1.022, 1.228] | failed |
| densef32 | medium | 1.009 [1.000, 1.021] | passed | 1.005 [0.997, 1.013] | passed |
| batchf64 | medium | 0.999 [0.995, 1.006] | passed | 1.019 [1.018, 1.022] | unverified |
| batchmvf64 | medium | 0.999 [0.998, 1.003] | passed | 1.013 [1.010, 1.015] | passed |
| family | medium | 1.002 [0.996, 1.014] | passed | 1.003 [0.990, 1.060] | unverified |
| add | medium | 1.000 [0.964, 1.040] | passed | 1.093 [1.061, 1.129] | failed |
| dot | medium | 1.003 [0.999, 1.008] | passed | 1.018 [1.013, 1.035] | unverified |
| norm | medium | 1.005 [1.001, 1.008] | passed | 1.028 [1.022, 1.862] | failed |
| complexf64 | medium | 1.005 [0.997, 1.012] | passed | 0.998 [0.993, 1.012] | passed |
| transpose | medium | 0.998 [0.909, 1.008] | passed | 1.006 [1.005, 1.010] | passed |
| dense | large | 1.005 [0.974, 1.118] | unverified | 1.121 [1.026, 1.131] | failed |
| strided | large | 1.085 [0.921, 1.285] | unverified | 1.026 [0.847, 1.296] | unverified |
| sparse | large | 0.999 [0.984, 1.018] | passed | 1.005 [0.962, 1.044] | unverified |
| particles | large | 0.998 [0.993, 1.002] | passed | 1.011 [1.004, 1.015] | passed |
| field | large | 1.007 [1.003, 1.011] | passed | 1.050 [1.043, 1.061] | failed |
| graph | large | 1.245 [1.187, 1.422] | failed | 2.395 [2.079, 2.609] | failed |
| contract | large | 0.995 [0.989, 0.998] | passed | 1.036 [1.029, 1.049] | failed |
| checkpoint | large | 1.000 [0.999, 1.001] | passed | 1.001 [1.000, 1.002] | passed |
| map | large | 1.013 [0.998, 1.029] | passed | 1.010 [0.988, 1.031] | unverified |
| stencil | large | 1.004 [0.995, 1.013] | passed | 1.011 [1.006, 1.018] | passed |
| convolution | large | 1.012 [0.998, 1.019] | passed | 0.998 [0.991, 1.011] | passed |
| sum | large | 1.001 [0.993, 1.008] | passed | 1.032 [1.026, 1.106] | failed |
| densef32 | large | 0.855 [0.813, 1.022] | passed | 1.188 [0.901, 1.914] | unverified |
| batchf64 | large | 1.009 [0.990, 1.024] | passed | 0.973 [0.952, 1.015] | passed |
| batchmvf64 | large | 0.997 [0.937, 1.005] | passed | 1.019 [1.006, 1.330] | unverified |
| family | large | 0.996 [0.990, 1.003] | passed | 0.993 [0.992, 0.999] | passed |
| add | large | 0.993 [0.988, 1.002] | passed | 1.014 [1.007, 1.020] | passed |
| dot | large | 1.005 [1.000, 1.019] | passed | 1.019 [1.010, 1.058] | unverified |
| norm | large | 1.006 [1.000, 1.016] | passed | 1.005 [1.001, 1.013] | passed |
| complexf64 | large | 1.018 [0.972, 1.189] | unverified | 0.977 [0.830, 1.030] | unverified |
| transpose | large | 1.000 [0.995, 1.006] | passed | 0.983 [0.978, 0.987] | passed |

## Physics scenarios

CPU wall time includes construction and assertions. Each scenario ran 11 times after warm-up.

| Scenario | Median (µs) | Min (µs) | Max (µs) |
| --- | ---: | ---: | ---: |
| mechanics | 10.317 | 10.223 | 18.257 |
| integrators | 13.220 | 13.118 | 13.704 |
| fields | 312.370 | 283.276 | 366.662 |
| stochastic | 128.618 | 120.017 | 138.898 |
| network | 42.187 | 40.955 | 53.356 |
| discrete | 27.963 | 26.847 | 38.627 |

[All ratios](matched.csv) · [Startup recovery](comparisons.csv) · [Timing margins](margins.csv) · [Exploration](trials.csv) · [Machine-readable summary](summary.json)
· [Worker, trace and stability measurements](diagnostics.csv)
