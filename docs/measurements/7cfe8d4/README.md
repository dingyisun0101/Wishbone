# Matched CPU and CUDA campaign at 7cfe8d4

**Decision — hold 0.0.1.** The driver completed 2,424 fresh processes and 26,664 timed samples with no validation errors. All 63 sets of direct, fixed and summary CPU controls had matching audited fingerprints. Performance failed the [release limits](../../contracts/release.md#sustained-performance). The intervals below describe this machine and executable.

| Ratio | Bound | Passed | Failed | Unverified |
| --- | ---: | ---: | ---: | ---: |
| Automatic / fastest complete fixed workload | 1.10 | 15 | 40 | 8 |
| Fixed CPU / direct request body | 1.05 | 20 | 9 | 34 |
| Summary / disabled collection | 1.02 | 5 | 13 | 45 |

Of 21 large cases, six cleared the overall limit, thirteen failed and two remained unverified. At medium size the counts were eight, nine and four. At small size they were one, eighteen and two. These are separate outcomes for individual cases. Significance is per comparison, with only four process blocks.

## Where time went

- For 131,075 F64 entries, the explicit two-slice update took 49.98 µs per step. Median internal times per step were 17.56 µs for addition, 13.30 µs for multiplication and 17.35 µs for writing the interior. The [single stencil](../../../benches/support/models.rs) took 18.38 µs for the same mathematical rule. The 12-worker Rust loop took about 13.45 µs. The separate public operations materialize an intermediate result and copy back into the selected region.
- A 384 × 385 by 385 × 387 complex F64 product stayed on the CPU. Automatic took 950.25 µs against 702.72 µs on the GPU. A cold transfer makes an isolated GPU product unattractive. The host model projected continued scaling beyond the measured CPU throughput. The follow-up caps the projected throughput at six effective workers for unbatched complex F64 matrix products. It keeps the actual worker ceiling and charges both input and output traffic.
- Automatic summation took 25.03 µs against 14.76 µs on the fixed GPU path. For 101 steps, the typical automatic sample used 86 GPU calls and uploaded one 8,388,632-byte input during the timed interval. The fixed GPU path had already uploaded that input at first use. The comparison retains the recurring cost of the automatic switch.

## Evidence and reproduction

[Build, device and process limits](build.txt) · [Small checks](checks.txt) · [Run order](results.manifest.json.gz) · [Raw process records](results.jsonl.gz) · [Per-profile throughput, first use and memory](profiles.csv) · [Fastest controls and break-even steps](comparisons.csv) · [Ratios and 95% block intervals](matched.csv)

The [prespecified analysis](../../contracts/benchmark-plan.md#prospective-matched-campaign) uses 11 samples for each configuration, four complete blocks, reversed configuration order in alternate blocks and all 256 ordered block resamples. It recomputes the fastest eligible complete run in each resample. An interval crossing the limit stays unverified. The direct control retains typed validation and numerical kernels. The audit runs outside the timer. It checks exposed plan details, without inspecting the internals of linked libraries.

Run at commit `7cfe8d4` with CUDA libraries visible. Limit the process group to the 12 logical CPUs in the build log and 11 GiB RAM, with swap disabled. The driver limits GPU work to 70% of units, 88 of 128 after hardware rounding, and allows up to 8 GiB device memory. The largest reported peak RSS was 352,509,952 bytes. Process RSS and numerical payload reservations are different measures. Memory reported by CUDA libraries outside the allocator and transient device peaks require separate measurements.

```sh
export WISHBONE_MEASURE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
cargo bench --locked --features cuda --bench compare --no-run
# Set EXE to the executable path printed by Cargo.
"$EXE" --check
python3 benches/campaign.py "$EXE" results.jsonl --workers 12 --samples 11 --sizes small medium large --blocks 4 --matched
python3 benches/matched.py results.jsonl results.manifest.json .
```

To regenerate only the tables, supply the two compressed inputs to `benches/matched.py` and a separate output directory. All measurements are specific to this revision. Compilation, runtime setup, per-sample preparation, first call and recurring steps have distinct costs. The break-even column uses preparation plus first use. Runtime initialization is listed separately.
