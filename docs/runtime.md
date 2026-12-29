# Runtime statistics and layout diagnostics

This design specifies how downstream applications can inspect [Wishbone's automatic layout changes](../README.md#automatic-layout-changes) and other numerical work. The runtime is part of Wishbone. Standalone callers and NSwan use the same statistics interface.

## Collection modes

| Mode | What the runtime collects |
| --- | --- |
| Disabled | No operation timings, counters or trace events. |
| Summary (default) | Aggregate operation counts, elapsed times, failures, allocations, memory use, data movement, emulation and layout changes. |
| Trace | Summary statistics plus individual events with timestamps, operation dependencies, shapes, dtypes and execution details. |

Count a bulk operation once. Adding two tensors of one million elements each counts as one addition over one million elements. Timing each scalar addition inside that operation would distort the measurement.

Keep statistics separate for each execution context. The caller can read cumulative totals, filter by operation and take snapshots without resetting another caller's counters. Collect a bounded trace or export it incrementally. Report any dropped events so a reader can tell when a trace is incomplete.

## Investigating layout changes

Take a snapshot after preparation, run a representative number of steps and take another snapshot. Use differences in counts and cumulative times to separate recurring costs from setup.

Report the [initial storage choice](storage.md#initial-selection) and its allocation cost separately. Count a layout change when a tensor moves from one representation to another. For example, starting directly in contiguous storage incurs no conversion. Expanding an existing uniform representation into a contiguous buffer incurs one.

The Summary API groups layout changes by triggering operation, access requirement, source layout and destination layout. For each group, report completed changes, bytes moved and total, mean, minimum and maximum duration. Report failed attempts and their cost separately. Keep summary memory use independent of the number of steps.

Sort by count to find frequent conversions, by total time to find the largest cumulative costs and by maximum duration to investigate individual stalls. Use Trace to follow one tensor by its logical identity across storage replacements.

### Checking that alternating operations reuse one layout

Consider an N × 3 position tensor. The particle update works across each row and the displacement measurement reduces each coordinate column. Wishbone selects a shared layout and kernels that can operate directly on it.

Repeat this check from both interleaved and separate-column storage. For a prepared run, take the first snapshot after preparation. For standalone calls, take it once both access patterns are known. Alternate the two operations for 100 more steps, then take the second snapshot.

| Statistic for the position tensor | Expected difference between snapshots |
| --- | ---: |
| Particle updates | 100 |
| Displacement measurements | 100 |
| Layout changes | 0 |
| Bytes moved for layout conversion | 0 |

Check that both starting layouts produce results consistent with the same numerical contract. Record any initial conversion separately. If either operation repeatedly repacks the tensor, even into a temporary buffer, that is a layout selection defect. Use Trace to identify the operation that triggered it.

## Timing rules

- Include conversion time in the triggering operation's elapsed time. Report it separately as a breakdown. Adding the two counts the same time twice.
- Measure elapsed time for the whole interval independently. Concurrent operation timings can overlap, so their sum can exceed wall time.
- Benchmark Disabled, Summary and Trace on the same workload. Report preparation cost separately from sustained throughput, including any layout changes that recur during execution.
