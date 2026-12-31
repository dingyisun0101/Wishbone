# Wishbone 0.0.1 release qualification

**Hold the release.** Two of 63 cases passed every [performance criterion](../../contracts/release.md#sustained-performance), the large family calculation and the large checkpoint. At least one comparison failed in 36 cases. The other 25 have inconclusive intervals. No threshold, size or required workload was removed.

## Qualification results

Each entry gives **passed / failed / unverified**. The [decision record](decision.json) summarizes the measured gates. The [qualification table](qualification.csv) gives all 189 ratios and their intervals, the measured revision per row and the number of distinct CPU plans. The [time margins](margins.csv) give the difference between the allowed and observed median time per step in nanoseconds. A negative margin exceeds the limit at the median. The interval determines the decision.

| Ratio | Limit | Small | Medium | Large | All |
| --- | ---: | --- | --- | --- | --- |
| Automatic with summary / fastest complete fixed reference | 1.10 | 0 / 15 / 6 | 9 / 7 / 5 | 12 / 8 / 1 | 21 / 30 / 12 |
| Fixed CPU disabled / direct checked CPU body | 1.05 | 1 / 1 / 19 | 7 / 2 / 12 | 13 / 1 / 7 | 21 / 4 / 38 |
| Fixed CPU summary / fixed CPU disabled | 1.02 | 0 / 3 / 18 | 0 / 4 / 17 | 4 / 4 / 13 | 4 / 11 / 48 |

The [primary build](build.txt) at `bc755dd` ran 2,424 processes across 606 profiles. The [follow-up build](checkpoint/build.txt) at `9273449` added an independent reference for the checkpoint fixture. Both revisions have identical library sources, CUDA sources, Cargo manifest and lockfile. Per the [follow-up plan](../../contracts/benchmark-plan.md#independent-dense-checkpoint-comparison), the 60 additional processes supply **all three** checkpoint rows. The other 60 cases use the primary build. The original [primary ratios](matched.csv) include one more overall pass than the final table. The [independent comparison](checkpoint/matched.csv) left the small checkpoint inconclusive. No samples were pooled across builds.

Each profile contributed 11 samples in each of four fresh processes. Profile order reversed on alternate blocks. The [analysis](../../../benches/matched.py) enumerates all 256 ordered block resamples, recalculates the fastest eligible complete reference each time and uses the 2.5th and 97.5th percentiles. All 63 direct and fixed CPU control groups matched on the separate plan audit. The audit preserves the actual admission and collection settings. Worker participation can vary within a fixed schedule. Four blocks leave substantial uncertainty for small overheads.

## Where the time went

The [primary profiles](profiles.csv) and [checkpoint profiles](checkpoint/profiles.csv) give preparation, first use, recurring medians, throughput, transfers, peak memory and the spread between process medians. The [primary comparisons](comparisons.csv) and [checkpoint comparisons](checkpoint/comparisons.csv) identify the fastest references and setup recovery counts. Startup and first use are separate from the sustained interval. A transfer during that interval is charged in full.

| Large workload | Previous automatic, µs | Current automatic, µs | Fastest reference, µs | Overall interval | Outcome |
| --- | ---: | ---: | ---: | --- | --- |
| Dense F64 product | 283.41 | 238.42 | 231.98 | 1.001–1.052 | Passed |
| Strided F64 product | 282.69 | 232.82 | 232.26 | 1.001–1.004 | Passed |
| Batched matrix-vector product | 46.10 | 32.98 | 31.51 | 1.013–1.052 | Passed |
| Sum | 24.60 | 14.81 | 14.59 | 1.010–1.018 | Passed |
| Dot product | 36.95 | 20.42 | 19.46 | 1.007–1.096 | Passed |
| Euclidean norm | 36.87 | 28.38 | 27.93 | 1.005–1.081 | Passed |
| Graph query | 0.965 | 0.523 | 0.272 | 1.886–1.942 | Failed |
| Explicit field update | 54.37 | 54.67 | 13.37 | 4.017–4.172 | Failed |

The [earlier measurements](../52894fd/profiles.csv) are separate runs. The [primary change table](change.csv) compares the same reference sets across those runs. The new [placement model](../../../src/accelerator/cuda/placement.rs) accounts for F64 scaling and repeated series with matching shapes and formats. Three sufficiently long series can influence the next first-use choice. A short series interrupts that prediction. Every input still needs a valid generation match before device reuse. This can pay for an upload too early if a previously repeated workload stops abruptly.

The [series table](series.csv) shows how much work moved to first use. Each cell below is the median across the four processes at the same position in the run. A series starts with newly prepared objects and one separately timed first call. The first series can also incur device preparation during its timed steps. After three matching series the planner can move the upload to the first call. The recurring interval still includes every transfer that occurs inside it.

| Large case | First call, series 1, µs | Per step, series 1, µs | First call, series 4, µs | Per step, series 4, µs |
| --- | ---: | ---: | ---: | ---: |
| Dot product | 240.9 | 829.57 | 1,531.5 | 19.94 |
| Sum | 4,357.8 | 254.68 | 752.5 | 14.84 |
| Dense F64 product | 5,163.9 | 767.39 | 536.5 | 238.23 |
| Batched matrix-vector product | 209.4 | 1,040.08 | 896.2 | 33.01 |

- **Graph queries.** Each step records four component reads. The previous fixed disabled and summary medians were 672 and 956 ns. They fell to 272 and 525 ns. The observed difference fell from 284 to 253 ns, while the allowed difference fell to 5.44 ns. One isolated [timer pair](../../../benches/reference/clock.rs) took 22.62 ns at the median across four processes, with the first of twelve samples per process reserved for warm-up. This diagnostic includes loop overhead and applies to this machine. No time was deducted from the comparison.
- **Field evolution.** Inclusive operation medians per step were 20.99 µs for addition, 14.24 µs for multiplication and 17.74 µs for the slice write. The stencil and convolution formulations took 18.06 and 18.13 µs against 13.36 and 14.04 µs. All three formulations failed independently.
- **Other large cases.** Sparse multiplication, particles, map and batched F64 matrix multiplication also failed overall. Contraction had a ratio of 1.062 with interval 1.034–1.103. It remains unverified. The [case-level evidence](qualification.csv) retains dispatch and collection failures even where overall performance passed.
- **Exploration.** The [trial totals](trials.csv) show 88 trials of medium addition over 44 samples, with 160,495 ns cumulative excess cost. There were no initial trials or budget overruns. The [runtime](../../contracts/runtime.md#bounded-active-exploration) requires eight baseline observations, permits at most two trials per profile and budgets twice the fastest baseline. The [trace measurements](trace.csv) ran separately in 21 fresh fixed CPU processes. Every audited trace plan matched the corresponding primary control.

## Stability and worker counts

The [stability sweep](stability.csv) covers 21 fixed working sets at 1, 8, 64 and 512 steps. All 924 samples had zero committed layout changes. The [memory summary](memory.csv) reports peak process RSS of 354,103,296 bytes, peak counted host payload of 18,879,240 bytes and peak numerical device allocation of 22,020,864 bytes. No automatic sample reported memory waits. These counters alone cannot rule out transient packing inside third-party kernels. The [strided contraction path](../../../src/contraction.rs) looks up resident inputs before gathering operands. The [mixed example](mixed.txt) uploaded 786,576 bytes for the first product and zero on the second.

One retained allocation changed with placement. The 513 products of a 48-row matrix with a vector return 513 × 48 × 8 = 196,992 bytes. The CPU held zero bytes after dropping the result. The GPU retained one output in the [pinned buffer pool](../../../src/memory/pinned.rs) at 64 and 512 automatic steps. The [follow-up](retention.jsonl.gz) compared fixed CPU and GPU at 512 steps and automatic execution at 1,024 and 2,048 steps. Each GPU run retained exactly 196,992 bytes after each sample. Both extended runs had the same peak host payload of 10,247,688 bytes and device allocation of 15,293,952 bytes as the 512-step automatic run. The pool can release idle buffers under pressure. To repeat the [check](../../../benches/retention.py), pass the primary executable and a fresh transcript path to `python3 benches/retention.py`.

The [worker sweep](workers.csv) repeats the large fixed CPU workloads with 1, 6 and 12 admitted workers in 63 fresh processes. The audit shows the participants observed in its single diagnostic step. An admission ceiling does not guarantee that every worker participated.

## Checkpoint and replay

The independent Rust comparison covers one positional dense real F64 tensor named `field`, with no aliases, labels or metadata. It checks canonical manifest bytes, region bindings and both SHA-256 digests, restores a writable field and doubles every component. [Compatibility tests](../../../tests/checkpoint_reference.rs) crossed both directions for all three sizes, including signed zero and a NaN payload. Changed data, a mismatched digest, a noncanonical manifest and a different dtype were rejected. Graph and shared-identity restoration use the ordinary correctness suite.

The [phase breakdown](checkpoint-summary.csv) uses a separate fixture with [72 observations](checkpoint.csv). Each capture shared the source allocation. All 36 compatible restorations shared the payload and all 36 caller-supplied byte copies required reconstruction. At 262,147 entries, median capture and verification took 815.31 and 817.52 µs on the shared path. Rebuilding took 1.19 µs and the first working update took 110.59 µs. The supplied path spent 105.10 µs copying the caller's buffer and 1,965.14 µs rebuilding it.

The [replay check](../../../benches/replacement.rs) matched the [pinned trajectory](trajectory.sha256) byte for byte with [one](replay-1.csv), [six](replay-6.csv) and [twelve](replay-12.csv) workers, including the restart. Each run checked 130 fields of 8,193 F64 values. The earlier [downstream inventory](../63c87f8/README.md#downstream-coverage) has separate scope.

## Verification and reproduction

The [default suite](default-suite.log.gz) passed 96 tests. The [CUDA workspace suite](workspace-full.log.gz) passed 120 with devices hidden. The eight [hardware tests](i3-hw.log.gz) also passed on the RTX 4090. All ten [lower-level CUDA probes](probes.log.gz) passed separately in release mode. The counts overlap across builds. The [initial hardware checks](hardware.log.gz) preceded the primary campaign. The [interop run](interop.log.gz) preceded the independent comparison. Formatting, default and CUDA Clippy with warnings denied, and rustdoc passed. The [ordinary driver](ordinary-checks.txt) and [instrumented follow-up](checkpoint/checks.txt) passed the same 174 checks. The [original driver](checks.txt) passed 173.

The [environment record](environment.txt) includes numerical library digests, the host CPU, memory, compiler flags, NumPy version and thread settings. The [primary scope](sweep-usage.txt), [follow-up](followup-usage.txt), [verification](final-usage.txt), [CUDA probes](probe-usage.txt) and [retention test](retention-usage.txt) used the same ceilings on this 32-thread host. The highest scope memory peak was 5,075,120,128 bytes including compilation. No scope recorded an out-of-memory event. Each scope allowed 12 logical CPUs and 11 GiB of RAM with swap disabled. The CUDA runs admitted one RTX 4090 partition of 88 of 128 units, below the 70% ceiling, with at most 8 GiB numerical device storage. The 70% limit applies to the share of execution units. The GPU utilization counter measures activity over a time window.

The [primary manifest](results.manifest.json.gz) and [transcript](results.jsonl.gz) contain the original order and samples. The [checkpoint manifest](checkpoint/results.manifest.json.gz) and [transcript](checkpoint/results.jsonl.gz) contain the independent comparison. [Stability](stability.jsonl.gz), [worker counts](workers.jsonl.gz) and [trace](trace.jsonl.gz) have separate transcripts.

Check the [artifact digests](evidence.sha256) with `sha256sum -c evidence.sha256` inside this directory. The list covers the raw evidence and generated tables.

Replay the [verifier](../../../benches/release_gate.py) from the repository root using the recorded Python and NumPy versions. It checks the schedules, implementations, controls, budgets and samples and recomputes both sets of profile, comparison and interval tables before assigning a decision. Exit status 1 means the measured gates require a hold. Status 2 indicates invalid evidence. A timing pass alone cannot authorize publication.

```sh
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python3 -m unittest discover -s benches -p test_release_gate.py
python3 benches/release_gate.py docs/measurements/bc755dd --output target/review
```

To reproduce the measurements, use a clean checkout per revision, the toolchain and CUDA libraries above, and one external scope at a time. In each checkout build the comparison driver with the following settings. Set `EXE` to the executable printed by Cargo and use a fresh output directory for each campaign.

```sh
export WISHBONE_MEASURE=1 WISHBONE_MEMORY_AUDIT=1
export CARGO_INCREMENTAL=0 CARGO_BUILD_JOBS=4 RAYON_NUM_THREADS=8
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo bench --locked --offline --features cuda --bench compare --no-run
"$EXE" --check
```

At `bc755dd` run the full campaign and its diagnostics.

```sh
python3 benches/campaign.py "$EXE" results.jsonl --matched --workers 12 --sizes small medium large --blocks 4 --samples 11
python3 benches/matched.py results.jsonl results.manifest.json .
python3 benches/stability.py "$EXE" stability.jsonl --workers 12
python3 benches/worker_sweep.py "$EXE" .
python3 benches/diagnostics.py "$EXE" trace.jsonl
```

At `9273449` use the additional reference. Run the interoperability check before the campaign.

```sh
cargo test --locked --offline --features cuda --test checkpoint_reference
python3 benches/campaign.py "$EXE" results.jsonl --matched --checkpoint-reference --cases checkpoint --workers 12 --sizes small medium large --blocks 4 --samples 11
python3 benches/matched.py results.jsonl results.manifest.json .
unset WISHBONE_MEASURE WISHBONE_MEMORY_AUDIT
cargo bench --locked --offline --bench replacement --no-run
# Use the replacement executable printed by Cargo.
"$REPLAY" --checkpoint 12
rustc --edition 2024 -O benches/reference/clock.rs -o target/clock
for block in 0 1 2 3
do
  target/clock > "timer-$block.csv"
done
```
