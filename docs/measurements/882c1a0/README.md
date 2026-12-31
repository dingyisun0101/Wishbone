# Wishbone 0.0.1 qualification

[Candidate `882c1a0`](https://github.com/dingyisun0101/Wishbone/tree/882c1a038dd391b49c3918853de4611a84123f9c) · [Full report](report/README.md) · [Results by workload](report/summary.json) · [Release criteria](../../contracts/release.md)

All 21 large workloads passed the [sustained performance comparison](report/README.md#sustained-performance-for-001) on this host. The largest upper endpoint was 1.0326 for the batched F64 matrix product. Each workload had to stay at or below 1.10 across its interval. The timings include recurring costs with automatic placement and `SUMMARY` at `CRITICAL`. See the [profile table](report/profiles.csv) for initialization and first use.

## Dot product and field evolution

| Large workload | Wishbone (µs/step) | Independent reference (µs/step) | Ratio | Resampling interval |
| --- | ---: | ---: | ---: | ---: |
| Real F64 dot product | 17.413 | 19.777, cuBLAS with pinned readback | 0.8805 | [0.8315, 0.8823] |
| Explicit field update | 10.543 | 13.969, Rust with 12 workers | 0.7547 | [0.7524, 0.7563] |

A retrospective assessment of the [prior campaign](../dd0da9c/README.md) gave a dot product failure and an inconclusive field update under the new rule. A fresh [focused baseline](baseline/plan.json) at `4a7ca9b` already passed both comparisons on the unchanged library. It measured 20.413 µs for the dot product and 10.566 µs for the field. That baseline used different processes from the full candidate run and does not enter its score.

The [CUDA adapter](../../../cuda/src/context/download/pinned.rs) now lets cuBLAS write a scalar directly to mapped host memory, avoiding a separate synchronous readback. The [runtime](../../../src/accelerator/cuda.rs) can recycle the page. Every request computes a fresh scalar. The caller sees the result only after the stream succeeds. The regular transfer path remains available under memory pressure or without mapping support.

The CPU field implementation is unchanged. The four [block medians](report/spread.csv) ranged from 10.46 to 10.60 µs. The earlier slowdown did not recur. These data do not establish its cause or rule out future variability. The explicit slice update was timed independently of the faster stencil formulation.

## Verification

The [verification run](verification/summary.json) and [timed catalog](report/catalog.csv) covered all 821 executable entries in 464 [scenarios](report/scenarios.csv) and verified 1,361 declarations against rustdoc. Both runs passed all [174 comparison checks](checks.txt). Formatting, Clippy, [25 Python tests](verification/python.log.gz) and the [mixed example](verification/mixed.log.gz) passed.

| Suite | Passed | Failed | Ignored in this suite |
| --- | ---: | ---: | ---: |
| [CPU](verification/cpu.log.gz) | 104 | 0 | 0 |
| [CUDA build with devices hidden](verification/cuda-hidden.log.gz) | 129 | 0 | 18 |
| [Hardware tests](verification/hardware.log.gz) | 8 | 0 | 0 |
| [CUDA probes](verification/probes.log.gz) | 10 | 0 | 0 |

The 18 hardware-dependent tests ran separately. The [driver regression](../../../tests/cuda_driver.rs) recycles one output page across changed operands and checks that invalid input leaves no readable result.

## Stability and remaining optimization

The [172 diagnostics](report/diagnostics.csv) included 63 worker comparisons, 21 traces, 84 stability runs and four retention checks. All traces matched their fixed CPU plans. No diagnostic reported a recurring layout change. In fresh processes the dot product retained zero bytes of numerical payload after one step and eight bytes after 8, 64 and 512 steps. These counters measure payload bytes. Operating system pages and driver bookkeeping have additional costs.

The batched matrix–vector calculation retained one 196,992-byte output allocation on the GPU path. The automatic runs at 1,024 and 2,048 steps stayed within the 512-step peak host and device allocations. Peak process-group memory was 6.31 GiB during verification and 2.27 GiB during benchmarking.

The [optimization targets](report/README.md#optimization-targets) remain separate from the release decision. Across all 63 workload and size combinations, the default threshold missed the fixed-reference time target in 30 cases, the dispatch target in eight and the collection target in 25. These groups overlap. The [trial ledger](report/trials.csv) also records 326,313 ns of cumulative exploration budget overruns for medium componentwise addition. The complete measurements include that time.

## Reproduction

The [plan](plan.json) and [environment](environment.json) record the candidate and settings. The Linux process group had 12 of 32 logical CPUs and an 11,915 MiB RAM limit with swap disabled. The RTX 4090 admitted 88 of 128 streaming multiprocessors and 8 GiB of numerical VRAM. The configured CUDA packages were NVRTC 12.9.86, cuBLAS 12.8.4.1, cuSPARSE 12.5.8.93 and nvJitLink 12.8.93.

The [standard procedure](../../../benches/README.md) used four complete blocks of 11 samples per profile with alternating order. All 2,940 timed processes were retained. The interval uses the 2.5th and 97.5th percentiles over all 256 ordered block resamples, choosing the fastest independent implementation afresh each time.

For a new run use a clean checkout of `882c1a0` and the [listed prerequisites](../../../benches/README.md#prerequisites). Ensure the shared libraries are on the loader search path before starting. An initial attempt at the earlier focused baseline failed to load the CUDA libraries and produced no valid report. The successful baseline and both candidate runs used the same library paths.

```sh
python3 benches/verify.py --offline --hardware
python3 benches/benchmark.py --offline --cuda --suite all --diagnostics
```

Run these commands from the repository root to replay the [frozen campaign](hashes.json) and the [focused baseline](baseline/hashes.json) in new directories.

```sh
python3 benches/report.py docs/measurements/882c1a0 --output target/replay-882c1a0
diff -ru docs/measurements/882c1a0/report target/replay-882c1a0
python3 benches/report.py docs/measurements/882c1a0/baseline --output target/replay-4a7ca9b
```
