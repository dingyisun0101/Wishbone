# Release criteria

## Wishbone and wishbone-cuda 0.0.6 · Wishbone Physics 0.0.5

- The optional [real-time mode](api/realtime.md) prepares CPU and CUDA calculations before the update loop. Measure latency on the target machine. Preparation provides no deadline guarantee.
- **Reproducibility change.** Indexed random streams use mapping 2. Reusing a seed and index from mapping 1 can change the sample. Restoration rejects mapping 1. Keep the original environment to continue an existing experiment. The snapshot schema label remains `v0.1`.
- Real scalars with a native Rust representation support `native()` before runtime setup. The returned component keeps all its bits. Use `components()` first for a complex value.
- For explicit SplitMix64 addresses, `stream.indexed(step, domain)?` prepares a borrowed handle for individual words and item-major blocks. Retrying an event leaves the ordinary cursor and bound axes unchanged.
- In a managed worker, take both [statistics snapshots](api/runtime.md#statistics) from the same task grant. Comparing independent grants or a grant and its host now returns a `Statistics` error, even when the counters match.
- **Physics change.** The thermal bath rejects positive damping that rounds away at the selected precision. Its noise variance uses the damping coefficient represented at that precision. Recheck simulations that used very small damping steps.

Record the exact revision and locked dependencies for experiments. Advance package versions and exact cross-crate pins together, regenerate the guides and catalogs, verify packaged dependencies from a fresh application and qualify the same revision. The performance records below refer to their stated versions.

[Wishbone 0.0.5 and Wishbone Physics 0.0.4](../measurements/0d74ea6/README.md) passed the package checks and all 21 sustained comparisons. The [report](../measurements/0d74ea6/report/README.md) separates these results from the optimization targets across three sizes.

[Wishbone 0.0.2 and Wishbone Physics 0.0.1](../measurements/a94382a/README.md) passed the sustained comparisons and package checks. The record distinguishes those comparisons from full logging and the separate PiP workloads.

Wishbone 0.0.1 must support correct, reproducible scientific calculations through a coherent public API and deliver competitive performance under sustained load. The [benchmark plan](benchmark-plan.md) defines how to collect the evidence.

**The [verified candidate at `882c1a0`](../measurements/882c1a0/README.md) passed all 21 sustained performance comparisons.** Verification covered every catalog entry and all 174 workload checks. See [packaging](#packaging) for the archive and downstream checks. The measurements apply to the recorded machine, numerical settings and working sets.

| Previously unresolved workload | Fastest independent reference | Median time ratio | Resampling interval | Outcome |
| --- | --- | ---: | ---: | --- |
| Dot product (`dot`) | cuBLAS with pinned memory | 0.8805 | [0.8315, 0.8823] | Passed |
| Explicit field update (`field`) | Rust, 12 workers | 0.7547 | [0.7524, 0.7563] | Passed |

The [earlier results](../measurements/dd0da9c/README.md) predate this rule. Their [retrospective assessment](../../benches/README.md#read-and-reproduce-the-report) had 19 passes, one failure and one inconclusive result. All four blocks for the new candidate were measured together under a [predeclared plan](../measurements/882c1a0/plan.json).

| Milestone | Objective |
| --- | --- |
| 0.0.1 | Provide a usable foundation for downstream scientific workloads and demonstrate the criteria below. |
| Immediately after the 0.0.1 implementation round | [Fully replace Physics-in-Parallel](implementation-plan.md#replacing-physics-in-parallel) with convenient object creation, reproducible random generation and coverage of remaining downstream needs. |
| Later 0.x releases | Expand numerical coverage and improve measured performance. Follow the [pre-1.0 policy](../../README.md#license-and-stability) and keep the native data contract at `v0.1`. |
| 1.0.0 | Establish stable public interfaces and persistent data compatibility guarantees. |

## Correctness comes first

Check the [public imports](api/imports.md#adding-or-moving-a-public-name) from outside the crate. Verify default startup and a complete ordinary calculation with the prelude alone. Check subject combinations, specialist paths and error recovery separately. Require the [catalog checks](../../benches/README.md#cover-the-public-api) to verify every declaration and exercise every callable entry and constant, including those that need a device.

For each case, specify the reference result, numerical precision, error bounds and required reproducibility before comparing speed. A candidate is ineligible if it fails any applicable requirement.

- Preserve component bits through storage changes and [native serialization](serialization.md), including signed zeros and NaN payloads.
- Preserve index identities, axis roles and object relationships. Check [borrowed and owned structural results](tensor-arithmetic.md#checking-structural-results) for matching values and correct write behavior. Check [matrix edits](objects.md#checking-a-matrix-edit) across dense and packed layouts, including [products after symmetry breaks](api/workloads.md#breaking-symmetry).
- Reject unsupported operations and implicit changes of domain or dtype. For [explicit dtype conversion](scalar.md#explicit-dtype-conversion), check exact values, rounding in both directions at ties and rejection of out-of-range values. Never silently discard numerical information.
- Check [domain violations](scalar.md#explicit-types-and-mathematical-domains) on scalar, dense, sparse, view and expression paths. Include signed zero divisors, invalid arguments in selected and unselected branches, multiple failures in different worker partitions and rollback of an affected matrix declaration. Verify the same logical error and unchanged destination on every eligible backend. Use separate cases for valid floating overflow and explicit conversion failure.
- Check [direct error reporting](api/README.md#failure-information) with statistics enabled and disabled. Verify both the error and the preserved state for a [failed tensor step](tensor-arithmetic.md#checking-a-writable-view), a failed layout replacement and [invalid serialized input](api/workloads.md#simulation-checkpointing).
- Verify the [snapshot integrity cases](integrity.md#verification-cases), including rejection of a changed payload and a mismatched manifest digest.
- For opt-in bitwise execution, [compare output bits across worker counts and schedules](backends.md#checking-worker-independence) on the same hardware and software build. Record the numerical settings, actual worker counts and kernel paths. Check accuracy separately and confirm unsupported requests fail before mutation.

## Sustained performance

For each of the 21 standard `large` workloads across the [seven families](backends.md#representative-workloads), compare **automatic Wishbone at the shipping defaults** (`Collection::SUMMARY` and `CRITICAL`) with the **fastest eligible independent implementation**. Use the ratio of median times per completed recurring step. The limit is **1.10 for each workload**. A faster workload cannot compensate for a slower one.

An independent reference runs the entire workload outside Wishbone’s object API and runtime under the same numerical, reproducibility, result residency, hardware, worker and memory constraints. Direct Rust and library implementations may share low-level kernels or [CUDA adapters](backends.md#collecting-measurements) with Wishbone. Exclude Wishbone’s own direct, fixed, CPU and GPU controls. Never combine individual operations from different winners. For serialization, match the representation, verification requirements and reconstructed result.

Use the [complete-block resampling procedure](benchmark-plan.md#prospective-matched-campaign), selecting the fastest eligible reference again in each resample. Apply the limit to unrounded endpoints.

- Pass when the upper endpoint is at most 1.10.
- Fail when the lower endpoint exceeds 1.10.
- Otherwise leave the result unverified. A missing comparison also leaves the workload unverified.

Measure [encoding and decoding](runtime.md#serialization-costs) on in-memory data. Include validation, hashing and any copies needed for a stable representation. Record peak live memory for retained snapshots and report the first calculation after deserialization separately. External transfer and durability costs are outside the release comparison.

Include [exploration](runtime.md#bounded-active-exploration) in automatic execution. Report the trial limits, observed costs and any overruns. Separate initial trials from sustained work. Charge every recurring trial to the measured interval. The sustained performance limit includes these costs.

### Optimization targets

Continue measuring all three sizes and both logging thresholds. Small and medium cases expose latency and scheduling costs. The following targets guide optimization after 0.0.1. Their individual outcomes do not block 0.0.1. Keep all correctness checks and report every comparison.

| Measure | Timed configuration | Comparison | Target time ratio |
| --- | --- | --- | ---: |
| Overall execution | Automatic Wishbone with `SUMMARY` | Fastest eligible fixed reference, including fixed Wishbone | ≤ 1.10 |
| Runtime dispatch and management | Fixed plan with `Collection::DISABLED` | Direct execution of the same kernels on the same layout | ≤ 1.05 |
| Statistics collection | Fixed plan with `SUMMARY` | Identical fixed plan with `Collection::DISABLED` | ≤ 1.02 |

Report the `NORMAL` full summaries and `CRITICAL` default separately. Fixed plans are internal benchmark controls. The [public runtime](api/runtime.md#runtime-access) manages its plans automatically. Hold the kernels, layout and operation sequence fixed when isolating overhead. Measure `Collection::TRACE` separately for diagnostics.

## Storage and memory

- Once the workload has stabilized, require zero recurring layout conversions and zero repeated full-tensor repacking. Count all [bounded working blocks](storage.md#working-blocks) in time and peak memory.
- Require zero intermediate payload copies on [compatible direct serialization paths](serialization.md#direct-buffer-access). Report conversion and copying separately for incompatible buffers.
- For fixed inputs and a fixed working set, require bounded memory use as the step count increases. Record peak live memory and investigate growth after warm-up.

## Evidence for a release

Run verification and the [complete campaign](../../benches/README.md) on the same clean candidate revision. Freeze the comparison in the plan before timing. Include CPU and CUDA, all three sizes and separate diagnostics. Require all 21 large workloads to pass, along with the correctness, reproducibility, storage and memory checks above. Focused runs and retrospective analyses can identify problems but cannot establish readiness.

Record inputs, configurations, repeated timings, variation, throughput, memory and all optimization ratios. Retain the raw evidence needed to reproduce the report.

Measure initialization, preparation and first conversion separately. Include every recurring cost in sustained time. Report the number of repetitions needed to recover any extra setup cost. If the recurring calculation saves no time, report that the extra setup cost is never recovered.

## Packaging

### Historical 0.0.1 publication

[Wishbone 0.0.1](https://crates.io/crates/wishbone/0.0.1) and [wishbone-cuda 0.0.1](https://crates.io/crates/wishbone-cuda/0.0.1) were published from `ed5d720`. The [release record](../measurements/ed5d720/qualification.json) includes the registry checksums, package sizes and verification totals. Downloaded archives matched the local publication archives byte for byte.

The release checkout passed the hardware procedure. Its rebuilt catalog and comparison executables had the same SHA-256 digests as the measured `882c1a0` binaries. Replaying the original samples reproduced all 21 sustained passes. The release assessment uses those measurements.

A separate consumer ran the [0.0.1 complex multiplication example](https://docs.rs/crate/wishbone/0.0.1/source/docs/readme/crates.md) with both feature sets, [particle motion](../../examples/particles.rs) with defaults and [mixed execution](../../examples/mixed.rs) with CUDA. The checks passed first against the extracted archives and then against crates.io with no local overrides. The default dependency tree excluded the CUDA crate. Rustdoc built the registry packages locally with both feature sets.

### Packaging the current workspace

Open the Wishbone and Wishbone Physics READMEs with the shared principle of explicit scientific choices, how the crate puts it into practice and a measured result from a named study. Explain why the API uses the precise vocabulary and conventions of mathematics and physics. Present individual methods as examples of that principle. State the workload and comparison clearly. Distinguish recurring costs from first use and whole scenarios from single steps. Introduce the worked example later as a demonstration of the design.

Keep application guidance for NVIDIA acceleration in [Wishbone’s CUDA memos](../readme/cuda/README.md), including the hardware example. The physics guide links to those memos. Reserve the [backend README](../../cuda/README.md) and [developer notes](../../cuda/docs/readme/README.md) for the implementation boundary, driver safety and backend maintenance.

The [0.0.5 release record](../measurements/0d74ea6/README.md) documents archive checks, fresh dependency resolution and registry status after publication. Earlier records remain in the [study index](../measurements/README.md).

The [main manifest](../../Cargo.toml), [CUDA manifest](../../cuda/Cargo.toml) and [physics manifest](../../physics/Cargo.toml) inherit the [MIT + NO ANTHROPIC License (MITNA-1.1.471)](../../LICENSE) from the workspace. Check that all three packages include the complete license text and third-party notices.

All three manifests target crates.io. The checkout uses local dependencies. Wishbone Physics 0.0.5 requires exactly Wishbone 0.0.6, which selects exactly wishbone-cuda 0.0.6 with the CUDA feature. The main archive includes the public catalog, examples, tests and benchmark tools. Historical measurement files stay in the repository. The [crate guide](../readme/crates.md), [physics guide](../../physics/docs/readme/crates.md) and [CUDA backend developer guide](../../cuda/docs/readme/crates.md) are generated from the repository READMEs. Repository installation commands follow the Git checkout. The generator pins the corresponding manifest versions in the registry guides. Update the package versions before publishing a breaking change. Run `python3 tools/user_docs.py` after changing a guide or release version. Verify the public links and execute the examples before packaging.

Keep search metadata in the individual manifests. The numerical crate uses tensor and linear algebra keywords, the physics crate uses simulation and dynamics terms, and the backend uses CUDA and GPU terms. All three share the `scientific` keyword and `science` category. Check the normalized manifests in the archives against the source metadata before publishing.

Use the workspace packaging command with cached dependencies to check the archives before publication.

```sh
set -eu
python3 tools/user_docs.py --check
python3 tools/test_memos.py --offline --hardware
cargo package --workspace --locked --offline --no-verify --target-dir target/license-check
for package in wishbone-0.0.6 wishbone-cuda-0.0.6 wishbone-physics-0.0.5; do
    tar -xOf "target/license-check/package/$package.crate" "$package/LICENSE" | cmp LICENSE -
done
```

This checks archive contents only. Verify the archives from a clean checkout and test an independent consumer with default features and with CUDA. Run `cargo publish --dry-run` without a local override for each package before upload. Publish `wishbone-cuda` first and check that the registry resolves its exact version before publishing `wishbone`. Publish Wishbone Physics last, after verifying the numerical dependency on crates.io. Repeat the consumer checks against the registry packages.
