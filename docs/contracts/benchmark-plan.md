# Phased benchmark plan

[Implementation phases](implementation-plan.md) · [Harness and case sizes](backends.md#running-the-comparison-harness) · [Release criteria](release.md) · [Historical results](../../README.md#performance-measurements)

**Goal.** Measure how automatic Wishbone compares with the fastest eligible fixed implementation for the same mathematical workload, precision and resource limits. Publish each result separately. Separate 0.0.1 qualification in B1–B5 from downstream replacement in B6. Record results against the measured revision. An earlier result cannot certify a new build.

Use the [reproduction guide](../../benches/README.md) to run the checks, freeze a campaign and regenerate the report from compressed observations. The CPU-only schedule excludes accelerator profiles. A complete device campaign includes the independent checkpoint reference in all four blocks.

## Catalog coverage

Both standard procedures require the [catalog checks](../../benches/README.md#cover-the-public-api). Verify static declarations against a fresh rustdoc build. Exercise every callable signature and constant, preserving separate receiver bounds, and record the complete checked scenarios in the benchmark report. An absent device leaves the hardware entries pending. The comparative workloads below measure selected mathematical tasks. Their performance criteria apply only to those workloads.

## Current evidence

| Phase | Available evidence | Remaining work |
| --- | --- | --- |
| B1–B2 | [Verification and complete API coverage](../measurements/dd0da9c/README.md#catalog-and-checks), [2,940 matched runs](../measurements/dd0da9c/report/README.md) and [two-way compatibility](../../tests/checkpoint_reference.rs) | Graph queries and checkpoints run on the host. The independent codec covers only the dense F64 fixture. |
| B3–B4 | [Per-profile costs](../measurements/dd0da9c/report/profiles.csv), [three ratios](../measurements/dd0da9c/report/matched.csv) and [performance by workload](../measurements/dd0da9c/README.md#sustained-calculations) | With full summaries, 33 overall failures and 11 inconclusive overall comparisons |
| B5 | [Worker counts and stability](../measurements/dd0da9c/report/diagnostics.csv) cover all 21 workloads | Hold 0.0.1. Repeat qualification after performance changes. |
| B6 | [Repeated replay and interval costs](../measurements/0e1635f/README.md), [all 24 inventory outcomes](../measurements/63c87f8/README.md#downstream-coverage), [independent trajectories](../measurements/52894fd/replacement/README.md) and [two prospective panels](../measurements/63c87f8/README.md#random-sampling) | Coverage and speed limits are listed by workload. No complete replacement claim. |

## B1 Freeze the comparison

Prepare the case manifest alongside [I5](implementation-plan.md#i5-release-workloads). Before timing, pin the commit and lockfile, Rust and numerical library versions, optimization and CPU target flags, CUDA driver and libraries, machine, eligible devices, worker counts and thread affinity. Describe operands, layout, initialization, index order, dtype, precision, seed, destination, operation order, placement, collection, result residency and verification rule. Identify the cases used for acceptance before looking at timings.

For every run, cap the **whole process group** at 40% of available logical CPU capacity and 40% of host RAM, including builds, helpers, nested library threads and concurrent trials. Use the tighter effective host or job limit, round down and reserve headroom for untracked memory. On a 32-thread host the integer ceiling is 12 workers. Set library thread counts explicitly. Use the GPU campaign limits of one device, at most 70% of its execution units and at most 8 GiB of numerical VRAM per device, reduced as needed for device capacity. Verify actual partitions and memory use. Never round a limit up or assume a Wishbone reservation covers a whole process. Stop a run that exceeds its budget and label the evidence invalid.

For a smaller allocation, reduce worker counts and internal budgets before launching. Skip a profile whose hard-coded reservation cannot fit. Record it as unverified.

**Exit.** Save the case manifest, resource enforcement settings and reference eligibility rules. Record unavailable profiles and the reason. A smaller input used after a capacity failure is a separate case.

## B2 Verify each workload

Run [small correctness cases](implementation-plan.md#small-correctness-cases) and the [untimed harness](backends.md#running-the-comparison-harness) first. Check the selected dtype and operation sequence on each proposed backend, including mixed CPU/GPU transitions. Recheck failures from [I1](implementation-plan.md#i1-arithmetic-and-failure-recovery), unchanged inputs, identity correspondence, error locations and [bitwise replay](backends.md#checking-worker-independence). For each measured shape, validate the first result and final trajectory against an independent reference outside the timed loop. Include required internal checks in the loop.

Use the [documented small, medium and large sizes](backends.md#running-the-comparison-harness). The following matrix links the seven families to the existing driver. Add fixtures where the driver covers only part of a contract.

| Family | Case identifiers | Discriminating comparison |
| --- | --- | --- |
| Dense algebra | `dense`, `strided`, `densef32`, `batchf64` | Compare contiguous and strided products against direct Rust, ndarray, faer, applicable BLAS and cuBLAS. Count packing and reusable inputs. |
| Sparse algebra | `sparse` | Apply both orientations without dense expansion. Compare CSR, faer and cuSPARSE. Admit a stencil only when the reference receives the same structural information. |
| Particles | `particles`, `family`, `batchmvf64` | Alternate position updates and reductions. Check reversed labels, shared and per-member rotations and changes of working layout. |
| Field evolution | `field`, `stencil`, `convolution`, `map` | Compare views, local formulas and direct loops. Compare identical boundary rules and update order. Multiplying before summing can change rounding. |
| Graphs | `graph` | Compare indexed queries with a direct adjacency or incidence representation. Include parallel edges, zero weights, isolated vertices and loops. |
| Contraction | `contract` | Compare index permutations with direct loops, ndarray and eligible matrix libraries. Charge repeated alignment or packing. |
| Checkpoints | `checkpoint` | Match capture, hashing, verification, restored identities and first working update. Compare compatible regions and imported bytes separately. Exclude external I/O. |

**Exit.** Every timed configuration has a correctness record. A mismatch excludes the configuration and remains a recorded failure. An unavailable independent reference leaves the affected comparison open.

## B3 Measure individual costs

Keep performance runs separate from the untimed correctness checks. Use the optimized [comparison driver](backends.md#collecting-measurements). Compare serial Rust, eligible library kernels, Rayon and SIMD paths, CPU, required GPU and automatic placement. Sweep one worker, intermediate widths and the admitted maximum. For mixed execution, record each actual processor and every transfer. Separate cold inputs, reusable resident inputs and final readback. A device-only result cannot compete with a required host result.

- Record process startup, runtime initialization, kernel compilation, preparation, first conversion, first completed call and recurring steps separately. The [driver](../../benches/support/runner.rs) supplies `setup_ns`, `first_ns` and `recurring_ns`. Measure process and runtime startup separately. Split out conversion or compilation only where observed, without adding it twice.
- Time wall-clock intervals through completion. Include synchronization, admission, movement, allocation, validation, exploration and cleanup that recur. Divide the recurring interval by completed steps. A trace is diagnostic. Nested event durations can overlap.
- Compare entrywise operations, reductions, complex products, norms, transposes and sparse updates on their applicable paths. Verify first-use cost recovery with the same output contract.

**Exit.** Provide per-step time, throughput, transfer and workspace bytes, observed worker participation and the cost of first use. Where Wishbone pays extra setup $C$ and saves $s>0$ per step, the break-even count is $\lceil C/s\rceil$. Report zero for no extra setup and no recovery for positive extra cost with $s\le0$.

## B4 Measure complete workloads and overhead

Use the [campaign script](../../benches/campaign.py) with `--matched --sizes small medium large --blocks 4 --samples 11` for the full comparison. Each configuration runs in a fresh process. A processor selection alone still allows internal scheduling choices. Confirm the actual kernels, plans, layouts, grouping, worker counts and transfers before attributing overhead.

| Release comparison | Numerator | Denominator | Limit |
| --- | --- | --- | ---: |
| Overall | Automatic Wishbone with `SUMMARY` at `NORMAL` | Fastest eligible fixed reference running the **entire** workload | 1.10 |
| Dispatch | Fixed-plan Wishbone with collection disabled | Same kernels and layouts invoked directly | 1.05 |
| Collection | Fixed plan with `SUMMARY` at `NORMAL` | Identical fixed plan with collection disabled | 1.02 |

The matched schedule also runs the shipping `CRITICAL` threshold on automatic and fixed CPU placement. Report these ratios separately against the same fixed references. Leave operation timings absent when a successful request has no retained diagnostic. Record the paired differences in nanoseconds within each block to distinguish fixed costs from speedups under sustained load.

The [release criteria](release.md#sustained-performance) own these limits. Use the ratio of the two median times for equal work. Never assemble the denominator from different winners for individual operations. Fixed plans are internal controls, with the same settings across both overhead comparisons. A trace run is separate.

Use 11 samples per configuration as a starting point, matching the existing campaign. Run repeated blocks in fresh processes and alternate the order of configurations. Keep steps fixed within a case. Predeclare the number of blocks, uncertainty method, confidence level and stopping rule. Save every sample, the block order and exclusions with reasons. Report medians, spread and uncertainty. Estimate ratio uncertainty by resampling complete independent blocks, recomputing the eligible minimum for each overall comparison. Repeat borderline cases according to the stopping rule. If uncertainty can change the conclusion, leave the case unverified. Select tuning settings on separate trials and confirm them on fresh runs.

**Exit.** Publish all three comparisons per representative case. The [earlier comparison](../measurements/93a9c52/workloads/README.md#what-these-ratios-establish) did not isolate dispatch. Use the matched I5 controls for that comparison. Retest the [field implementations](../measurements/179cbca/README.md) separately so a faster formulation cannot conceal a regression in an existing one.

### Prospective matched campaign

For the first instrumented candidate, use four complete fresh-process blocks at the three documented sizes. Alternate profile order by block. Each profile has 11 samples with the fixed step counts in `benches/campaign.py`. A case within 3% of a limit or with a confidence interval crossing it at the two-block midpoint always receives the remaining two blocks. Run them for the other cases too and stop at four without discarding slow processes. Repeat after tuning using a distinct revision and output directory.

Resample complete blocks with replacement. Enumerate all 256 ordered resamples of four blocks, using the median of all retained samples per profile and the minimum eligible complete reference in each resample. Report the 2.5 and 97.5 percentile ratios. A missing profile, a failed check, a mismatched fixed schedule or a limit inside the interval leaves the comparison unverified. A lower endpoint strictly above the limit fails. An upper endpoint at or below it passes. Four blocks give exploratory uncertainty bounds and limited sensitivity to shifts over longer periods.

Build the internal controls with `WISHBONE_MEASURE=1` and use `--matched`. A direct call invokes the same checked CPU request body without per-request runtime admission, placement lookup or statistics. The fixed run uses normal admission with CPU placement and the same deterministic shape-based kernel selection. Both retain the numerical worker pool, allocation accounting, materialization, validation and completion checks. Audit a separate post-timing step for operation order, dtype, shape, observed view layouts and strides, kernel flags and parallel block geometry. Worker participation can vary within the same schedule. Compare these controls only after their fingerprints agree. No benchmark mode is compiled into ordinary library builds.

The untimed audit follows each control's own admission and collection settings. It records worker flags independently of adaptive scheduling. Record the setup and first-use trial counts separately from recurring trial counts, excess time and budget overruns. After the matched campaign, [measure trace collection](../../benches/diagnostics.py) in a separate process per large fixed CPU workload. Keep these timings outside all three ratios.

### Independent dense checkpoint comparison

Keep the four-block release transcript at `bc755dd` unchanged. The only fixed reference for its checkpoint was Wishbone itself. Qualify that workload separately with the [Rust codec](../../benches/reference/checkpoint.rs) and the same candidate library. Before measuring it, require [two-way compatibility and rejection checks](../../tests/checkpoint_reference.rs). The reference supports exactly the single positional tensor, empty metadata, little-endian dense real F64 and root `field` used in this case. Each step captures immutable data, computes both digests, imports the named region, checks the canonical manifest and payload, restores writable data and performs the first multiplication. Check every resulting component.

Use `--matched --checkpoint-reference --cases checkpoint --sizes small medium large --blocks 4 --samples 11` with the same worker ceiling. Include the one-worker Rust implementation and repeat all four existing profiles. Use the same order reversal, 31 timed steps and complete-block resampling method. Publish these 60 processes separately. Use the follow-up for all three checkpoint decisions, regardless of which result is faster. Preserve the original rows for comparison and use the original 60 non-checkpoint cases unchanged. A missing or incompatible reference leaves the independent comparison open.

## B5 Verify stability and decide release readiness

Repeat the same working set over increasing step counts. Check [alternating operations](runtime.md#checking-that-alternating-operations-reuse-one-layout), [symmetry edits](runtime.md#checking-symmetry-changes), concurrent callers and [memory pressure](runtime.md#checking-temporary-memory-pressure). Track host peak resident memory, device peak usage, retained allocations, [packing](runtime.md#kernel-workspace), layout conversions, waits and [serialization costs](runtime.md#serialization-costs) separately. Check zero recurring full repacks or layout conversions after stabilization, bounded workspace and zero intermediate payload copies for compatible direct serialization.

**Exit.** Store the manifest, raw samples, validation results, per-case ratios, memory observations and reproduction commands with the measured revision. Label each required result passed, failed or unverified. No average can offset a missing or failed case. For a regression, identify the dominant measured cost, change one factor and rerun the affected correctness and comparison cases before repeating the release matrix.

## B6 Verify downstream replacement

After [I6–I8](implementation-plan.md#replacing-physics-in-parallel), extend the matrix to the [24 reviewed capabilities](pip-coverage.md). Use the pinned PiP references, direct implementations and Wishbone-only caller workloads. Compare formulas, scalar accuracy, sample generation, replay after restart, counts, boundary maps, search, ordered reductions, endpoint lookup and edge contributions. Follow the [sampling qualification plan](randomness-checks.md#evidence-required-from-wishbone) for statistical and allocation checks. Time preparation, repeat use, coordinate changes and reconstruction separately.

**Exit.** Report the outcome for each downstream requirement, including numerical differences, replay scope, steady throughput, memory and any uncovered case. Keep this evidence separate from the seven-family 0.0.1 decision.
