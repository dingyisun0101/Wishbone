# Scientific regression checks and prepared CUDA latency

[Measurements](../README.md) · [Reproduction procedure](../../../benches/README.md#prepared-cuda-latency) · [Raw trials](latency.csv) · [Catalog results](catalog-summary.json) · [Scenario timings](scenarios.csv) · [Catalog data](catalog.json.gz)

The numerical revision is `525bdedd12d2e4be5195e39b74884f69a0d61d7d`. This record covers the review fixes and the CUDA probe on a single workstation. Earlier published performance comparisons belong to their cited revisions. These timings give no hard deadline guarantee.

The single-probe case completed all 12,288 steps within 1 ms on this machine. The full-field case exceeded 1 ms twice. With competing GPU work the single-probe case exceeded 1 ms 29 times. The schedule of competing calls and host wakeups can affect the tail.

## Scientific checks

| Check | Evidence |
| --- | --- |
| Joint sampling | [512 draws per generator](../../../tests/joint.rs) check all four sign combinations, paired permutations, replay and forced branches of a mixture. Mapping revision 2 keeps prepared joint draws in the correct nested domain. |
| Numerical stability | [Both precisions](../../../tests/scientific.rs) exercise identity systems with very small and large right-hand sides, shifted variance and linear regression, labeled permutations and atomic failure at integer limits. |
| Physics | [An independent test](../../../physics/tests/invariants.rs) checks second and fourth order refinement, bounds harmonic energy over 4,096 Verlet steps and checks the second moment of 8,192 weakly damped particles from rest. The ensemble check concerns one step. |
| Retained memory | [Allocation checks](../../../tests/reservations.rs) verify denied numerical copies and accounting for the last handle to a sparse snapshot. [Sparse planning](../../../tests/sparse_plans.rs) checks reuse after multiple products, invalidation and eviction. |
| Device equivalence | [The device integration suite](../../../tests/realtime_cuda.rs) compares three evolving probes with CPU execution for 96 steps on 257 entries and then compares the complete checkpoint payloads byte for byte. |

## Prepared CUDA steps

Each fresh process runs the three cases in the order shown. Each attempts 4,096 updates on 65,536 real F64 entries with one outstanding operation. The boundary alternates between 2 and 1. The first interior point changes on every accepted update. A separate CPU recurrence computes the expected sequence before timing. Every read must agree exactly. A busy attempt leaves the reference step unchanged. Completion counts and two final field values are checked again after download. A competing job negates 262,144 real F64 entries on the same GPU.

The timer includes the boundary write, submission, polling and probe read. The correctness assertion runs after the timer. Times below are in microseconds. The median is the median of three per-process medians. The tail columns give the highest percentile seen across the three runs. Counts span all three runs. Setup, handoff times and per-run maxima are in the CSV.

| Readback | Completed | Median | p99 | p99.9 | Maximum | Over 1 ms | Busy |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Whole field | 12,288 | 89.04 | 245.02 | 893.63 | 1292.62 | 2 | 0 |
| One probe | 12,288 | 17.65 | 143.09 | 763.70 | 832.27 | 0 | 0 |
| One probe with competing work | 12,288 | 192.81 | 954.02 | 1104.82 | 1584.48 | 29 | 0 |

## Reproduction

The host used an Intel Core i9-13900KF, NVIDIA GeForce RTX 4090, driver 580.196.11 and Rust 1.100.1. The GPU jobs ran with eight logical CPUs and 8 GiB of host memory. The host workspace tests used a separate four-CPU job with 2,900 MiB. Together these fit the 40% host limits. The latency benchmark requested four CPU workers, 512 MiB each for host and device numerical buffers and at most 70% of one GPU. The driver admitted 88 of 128 SMs. The benchmark used the default logging level and a 1 ms reporting threshold.

The workspace passed 155 tests with both features and CUDA hidden, with 22 ignored tests. The physical runs passed 12 integration tests and 10 optimized backend probes. The user guides passed 15 examples with hardware enabled. The timed catalog checked 911 executable entries in 477 scenarios and verified 1,647 declarations against rustdoc. The Python procedure suite passed 26 tests. Counts from different builds overlap.

```sh
CUDA_VISIBLE_DEVICES="" cargo test --locked --workspace --all-features --no-fail-fast -- --test-threads=1
cargo test --locked --all-features -p wishbone -p wishbone-physics --tests -- --ignored --test-threads=1
cargo test --locked --release -p wishbone-cuda --features realtime --lib -- --ignored --test-threads=1
python3 tools/test_memos.py --hardware
python3 -m unittest discover -s benches
python3 benches/catalog.py --cuda --workers 4
for trial in 1 2 3; do
  cargo bench --locked --features realtime,cuda --bench realtime_cuda > "latency-$trial.csv"
done
```

Use a fresh directory for every catalog run. Set the CUDA library paths and CPU and memory limits before starting. Follow the [second-host procedure](../../../benches/README.md#continuous-verification) before making cross-device claims.
