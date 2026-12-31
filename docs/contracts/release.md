# Release criteria

These acceptance criteria apply to [Wishbone 0.0.1](README.md). The [benchmark plan](benchmark-plan.md) specifies how to qualify each case. **Hold the release.** The [latest comparison](../measurements/dd0da9c/README.md) covers all 63 cases and includes the independent dense F64 checkpoint comparison. With full summaries, overall execution failed 33 limits, dispatch failed eight and collection failed 30. Four cases passed all three limits, 37 failed at least one and 22 remain inconclusive. With critical-only logging, six cases passed all three limits, 34 failed and 23 remain inconclusive. See also the [earlier qualification](../measurements/bc755dd/README.md).

| Milestone | Objective |
| --- | --- |
| 0.0.1 | Provide a usable foundation for downstream scientific workloads and demonstrate the criteria below. |
| Immediately after the 0.0.1 implementation round | [Fully replace Physics-in-Parallel](implementation-plan.md#replacing-physics-in-parallel) with convenient object creation, reproducible random generation and coverage of remaining downstream needs. |
| Later 0.x releases | Expand numerical coverage and improve measured performance. Follow the [pre-1.0 policy](../../README.md#pre-10-policy) and keep the native data contract at `v0.1`. |
| 1.0.0 | Establish stable public interfaces and persistent data compatibility guarantees. |

## Correctness comes first

Check the [public imports](api/imports.md#adding-or-moving-a-public-name) from outside the crate. Verify default startup and a complete ordinary calculation with the prelude alone. Check subject combinations, specialist paths and error recovery separately.

For each case, specify the reference result, numerical precision, error bounds and required reproducibility before comparing speed. A candidate is ineligible if it fails any applicable requirement.

- Preserve component bits through storage changes and [native serialization](serialization.md), including signed zeros and NaN payloads.
- Preserve index identities, axis roles and object relationships. Check [borrowed and owned structural results](tensor-arithmetic.md#checking-structural-results) for matching values and correct write behavior. Check [matrix edits](objects.md#checking-a-matrix-edit) across dense and packed layouts, including [products after symmetry breaks](api/workloads.md#breaking-symmetry).
- Reject unsupported operations and implicit changes of domain or dtype. For [explicit dtype conversion](scalar.md#explicit-dtype-conversion), check exact values, rounding in both directions at ties and rejection of out-of-range values. Never silently discard numerical information.
- Check [domain violations](scalar.md#explicit-types-and-mathematical-domains) on scalar, dense, sparse, view and expression paths. Include signed zero divisors, invalid arguments in selected and unselected branches, multiple failures in different worker partitions and rollback of an affected matrix declaration. Verify the same logical error and unchanged destination on every eligible backend. Use separate cases for valid floating overflow and explicit conversion failure.
- Check [direct error reporting](api/README.md#failure-information) with statistics enabled and disabled. Verify both the error and the preserved state for a [failed tensor step](tensor-arithmetic.md#checking-a-writable-view), a failed layout replacement and [invalid serialized input](api/workloads.md#simulation-checkpointing).
- Verify the [snapshot integrity cases](integrity.md#verification-cases), including rejection of a changed payload and a mismatched manifest digest.
- For opt-in bitwise execution, [compare output bits across worker counts and schedules](backends.md#checking-worker-independence) on the same hardware and software build. Record the numerical settings, actual worker counts and kernel paths. Check accuracy separately and confirm unsupported requests fail before mutation.

## Sustained performance

Apply all three limits independently to each representative sustained case in the [seven workload families](backends.md#representative-workloads). Compare elapsed times for the same amount of completed work. The overall limit includes runtime management and `Collection::SUMMARY` statistics. The two overhead limits give no additional allowance.

| Measure | Timed configuration | Comparison | Maximum time ratio |
| --- | --- | --- | ---: |
| Overall execution | Automatic Wishbone with `SUMMARY` at `NORMAL` | Fastest eligible manually configured reference for the complete workload | 1.10 |
| Runtime dispatch and management | Wishbone executing a fixed plan with `Collection::DISABLED` | Direct execution of the same kernels on the same layout | 1.05 |
| Statistics collection | Fixed plan with `SUMMARY` at `NORMAL` | Identical fixed plan with `Collection::DISABLED` | 1.02 |

Compare direct custom Rust, direct ndarray where applicable, fixed-plan Wishbone and automatic Wishbone. Select the fastest eligible fixed reference that runs the **entire** workload under the same numerical, reproducibility, hardware, worker and memory constraints. A sum of the best times from separately tuned operations is ineligible. For serialization, match the representation, verification requirements and reconstructed result.

Measure [encoding and decoding](runtime.md#serialization-costs) on in-memory data. Include validation, hashing and any copies needed for a stable representation. Record peak live memory for retained snapshots and report the first calculation after deserialization separately. External transfer and durability costs are outside the release comparison.

Include [exploration](runtime.md#bounded-active-exploration) in automatic execution. Report the trial limits, observed costs and any overruns. Separate initial trials from sustained work. Charge every recurring trial to the measured interval. The overall performance limit includes these costs.

Report the same comparisons for the default `CRITICAL` threshold separately. Keep the full summaries in the acceptance test so filtering cannot hide collection overhead.

Fixed plans are internal benchmark controls. The [public runtime](api/runtime.md#runtime-access) manages its plans automatically. Hold the kernels, layout and operation sequence fixed when isolating overhead. This prevents a different plan chosen with `Collection::DISABLED` from distorting the cost attributed to statistics. Measure `Collection::TRACE` separately for diagnostics.

For example, if the best eligible reference takes 100 ms, automatic Wishbone with `Collection::SUMMARY` must take at most 110 ms. A result of 111 ms fails that case regardless of the average across the suite.

## Storage and memory

- Once the workload has stabilized, require zero recurring layout conversions and zero repeated full-tensor repacking. Count all [bounded working blocks](storage.md#working-blocks) in time and peak memory.
- Require zero intermediate payload copies on [compatible direct serialization paths](serialization.md#direct-buffer-access). Report conversion and copying separately for incompatible buffers.
- For fixed inputs and a fixed working set, require bounded memory use as the step count increases. Record peak live memory and investigate growth after warm-up.

## Evidence for a release

Record the inputs, workload sizes, configurations and repeated timings described in the [benchmark plan](benchmark-plan.md#b4-measure-complete-workloads-and-overhead). For each ratio, divide the median elapsed time of the timed configuration by the median elapsed time of its comparison. Report the timings, variation, throughput, memory and all three ratios for each case. Missing required comparisons or results too uncertain to establish a pass remain unverified. An average cannot compensate for a failed or unverified case.

Measure initialization, preparation and first conversion separately. Include every recurring cost in sustained time. Report the number of repetitions needed to recover any extra setup cost. If the recurring calculation saves no time, report that the extra setup cost is never recovered.
