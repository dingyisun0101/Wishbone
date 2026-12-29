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

The Summary API groups layout changes by triggering operation, access requirement, source layout and destination layout. For each group, report completed changes, bytes moved and total, mean, minimum and maximum duration. Report failed attempts and their cost separately. Keep summary memory use independent of the number of steps.

Sort by count to find frequent conversions, by total time to find the largest cumulative costs and by maximum duration to investigate individual stalls. Use Trace to follow one tensor by its logical identity across storage replacements.

### Example

Suppose two routines use the same particle positions. One requires contiguous coordinate columns. The other requires each particle's coordinates to be contiguous. The following illustrative numbers cover 100 sequential steps after preparation.

| Trigger | Required layout change | Count | Total time | Mean time |
| --- | --- | ---: | ---: | ---: |
| Measure displacement | Interleaved to separate columns | 100 | 120 ms | 1.2 ms |
| Advance particles | Separate columns to interleaved | 100 | 80 ms | 0.8 ms |

The tensor changes layout twice per step. If those steps took 2 seconds, the conversions occupied 200 ms, or 10% of elapsed time. Check whether either routine can accept a strided view. If measurements are independent and use the same state, group those that require the same layout. Repeat the measurement with identical inputs and verify numerical agreement before attributing a speedup to the change.

## Timing rules

- Include conversion time in the triggering operation's elapsed time. Report it separately as a breakdown. Adding the two counts the same time twice.
- Measure elapsed time for the whole interval independently. Concurrent operation timings can overlap, so their sum can exceed wall time.
- Benchmark Disabled, Summary and Trace on the same workload. Report preparation cost separately from sustained throughput, including any layout changes that recur during execution.
