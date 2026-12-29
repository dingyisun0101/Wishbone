# Runtime statistics and layout selection

The runtime uses operation frequencies to guide [Wishbone's automatic layout changes](../README.md#automatic-layout-changes). Standalone callers and NSwan can inspect those decisions and their costs through the same statistics interface.

## Collection modes

| Mode | What the runtime collects |
| --- | --- |
| Disabled | No operation timings, counters or trace events. |
| Summary (default) | Aggregate operation counts, elapsed times, failures, allocations, memory use, data movement, emulation and layout changes. |
| Trace | Summary statistics plus individual events with timestamps, operation dependencies, shapes, dtypes and execution details. |

Count a bulk operation once. Adding two tensors of one million elements each counts as one addition over one million elements. Timing each scalar addition inside that operation would distort the measurement.

Keep statistics separate for each execution context. The caller can read cumulative totals, filter by operation and take snapshots without resetting another caller's counters. Collect a bounded trace or export it incrementally. Report any dropped events so a reader can tell when a trace is incomplete.

## Choosing a layout for one tensor

Keep a bounded profile for each active tensor in Summary and Trace modes. Associate it with the tensor's logical identity across moves and storage replacements. Attribute operations through views to the underlying tensor, retaining the access pattern. An independent copy starts its own history. Two tensors of identical type and shape can favor different layouts.

Count operations at the boundary of a numerical call. Distinguish how the tensor participates, including reads, writes and traversal along different axes. For example, multiplying $A x$ and $A^{\mathsf T} y$ can put different demands on the same matrix $A$. Record one call even if several workers execute it. Count each participating tensor once in its own profile without adding the call's duration repeatedly to the overall elapsed time.

1. Determine which layouts and kernels support **all** known operations within the numerical contract and memory budget. An infrequent operation retains its compatibility requirements.
2. Use known repetition counts in a prepared run and observed frequencies for standalone calls. Among eligible choices, prioritize the fastest projected execution of the most frequent operation on this tensor. Use projected total running time to resolve ties.
3. For an optional change, estimate savings over the expected remaining repetitions. Include the cost of the other operations, new bindings and data movement. Keep the current layout if the projected net benefit is uncertain or too small to recover the change. Timing the current layout alone cannot establish the speed of another layout.
4. Reuse the selected plan. A single rare call or a temporary lead in the counters must not undo a stable choice. A sustained change of workload can justify reassessment. Keep the complete set of required capabilities even as the frequencies change.

With collection Disabled, use the prepared workload and known access requirements. Required conversions still apply. There is no frequency estimate from unrecorded calls.

### Safe replacement

Collecting observations and replacing storage are separate actions. Reads can contribute to the profile while the representation is borrowed. An optional replacement waits until the owner has exclusive access and can confirm the plan still applies. A live view must remain valid. If an optional optimization fails, keep the compatible representation. A required conversion follows the [storage failure rules](storage.md#adapting-to-requests).

Resolve the layout and execution routine before processing the entries of a bulk operation. Workers can reuse that decision throughout the operation. A prepared loop can reuse it across iterations while its bindings remain valid.

## Investigating layout changes

Take a snapshot after preparation, run a representative number of steps and take another snapshot. Use differences in counts and cumulative times to separate recurring costs from setup.

Report the [initial storage choice](storage.md#initial-selection) and its allocation cost separately. Count a layout change when a tensor moves from one representation to another. For example, starting directly in contiguous storage incurs no conversion. Expanding an existing uniform representation into a contiguous buffer incurs one.

The Summary API groups layout changes by triggering operation, access requirement, source layout and destination layout. For each group, report completed changes, bytes moved and total, mean, minimum and maximum duration. Report failed attempts and their cost separately. Keep summary memory use independent of the number of steps.

Sort by count to find frequent conversions, by total time to find the largest cumulative costs and by maximum duration to investigate individual stalls. Use Trace to follow one tensor by its logical identity across storage replacements.

### Checking independent profiles

Use two tensors of the same shape and dtype. On the first, perform 99 row updates and one column reduction. On the second, reverse the counts. Check that each profile identifies its own most frequent operation, including when the calls use views. Verify that both operations remain available on both tensors. The same layout can win for both if it serves both patterns efficiently.

### Checking that alternating operations reuse one layout

Consider an N × 3 position tensor. The particle update works across each row and the displacement measurement reduces each coordinate column. Wishbone selects a shared layout and kernels that can operate directly on it.

Repeat this check from both interleaved and separate-column storage. For a prepared run, take the first snapshot after preparation. For standalone calls, take it once the layout for the alternating workload is selected. Alternate the two operations for 100 more steps, then take the second snapshot.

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
