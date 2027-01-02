# Measuring a scientific workload

[Wishbone](../../README.md) · [All memos](README.md)

How long does it take to advance the ensemble by one accepted step? Decide first whether the next consumer needs a full field on the host, a scalar observable or another device calculation. Compare implementations that return the same result to the same place.

## A timing worksheet

| Phase | Include | Report |
| --- | --- | --- |
| Setup | Runtime startup, allocation, initial conversion, plan construction | Once per workload |
| First use | First completed operation and any kernel compilation | Separately |
| Repeated steps | All required reads, writes, transfers, reductions and recurring conversions | Time per completed step and variation across runs |
| Restart | Capture, transfer, restore and the first resumed step | Separately at the actual checkpoint frequency |

If initialization costs an extra 40 ms and saves 2 µs per step, the savings equal the extra cost after 20,000 steps. Count a layout change on every step as a recurring cost. If a plan saves no recurring time, more repetitions cannot pay back extra setup.

![An extra 40 ms at setup breaks even after 20,000 steps if each saves 2 µs.](../figures/setup-cost.svg)

## Reading the sustained comparison

Divide Wishbone's recurring time by the time of the fastest eligible independent reference for the same workload. The vertical line at 1 marks equal time. In the [0.0.2 study](../measurements/a94382a/report/README.md#sustained-performance), even the upper endpoint of each measured interval had to stay at or below 1.10. The field update took about 79% of its reference time. Three matrix workloads took slightly longer than their references and still met the criterion.

![Twenty-one large workloads sorted by relative time. All interval upper endpoints fall below the 1.10 limit.](../figures/sustained.svg)

The [source table](../measurements/a94382a/report/critical.csv) records the ratio and its interval for each size. The plot uses the large workloads and critical-only logging. Small inputs, different references and diagnostic logging can give quite different results.

## Verify mixed execution

Use a fresh [task grant](runtime.md#measure-a-task-inside-a-long-lived-worker) for each independent calculation. A visible GPU, an assigned device and a completed GPU operation answer different questions.

1. Set `NORMAL` on the grant before the first snapshot. Measure the numerical update separately from initialization and reporting. Check `incomplete()` before interpreting a zero.
2. Verify the expected operations on each processor. For example, a forward and inverse Fourier transform per step should produce two transform requests per completed step. A reduction for a diagnostic cannot establish that the field evolved on the device.
3. Check failures alongside the processor counts. For a failure-free row, `gpu` counts GPU requests and `calls - gpu` counts the rest. To distinguish successful calls after an error, use a complete `TRACE` interval and check both the operation and the outcome. One request may launch several kernels.
4. Compare the results after the transfer or restart your application actually performs. Match dtype, coordinates, seeds, time steps and output frequency. Use exact comparisons for discrete identities and the calculation's specified tolerance for floating-point observables.

Prepared [real-time steps](runtime.md#when-the-application-supplies-the-clock) have separate counters. Measure their completion and readback directly.

## Diagnose before rewriting

1. Compare the [particle example](../../examples/particles.rs) with the same model at the intended working size. Confirm the coordinates by particle identity.
2. Enable `NORMAL` logging for a short interval. Inspect operations, bytes moved, layout changes and the selected processor.
3. Investigate repeated transfers or conversions. Time again using your production logging policy and a fixed CPU, GPU and memory budget.

In the 0.0.2 study, automatic field updates took 10.54 µs per step versus 13.33 µs for a 12-worker Rust reference. In a separate ordered-ring workload, a 12-worker Wishbone composition took 122.11 µs versus 10.83 µs for a direct loop. The equivalent output and measured operating conditions matter when choosing a library for a specific calculation.

[Runtime diagnostics](runtime.md) · [Execution choices](execution.md) · [Measuring GPU performance](cuda/performance.md) · [Benchmark procedure](../../benches/README.md)
