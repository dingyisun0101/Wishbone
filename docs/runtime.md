# Runtime statistics and layout selection

The runtime uses operation frequencies to guide [Wishbone's automatic layout changes](../README.md#automatic-layout-changes). Standalone callers and NSwan can inspect those decisions and their costs through the same statistics interface.

## Lifetime and scope

The application must call [`Runtime::setup(config)`](api/runtime.md#runtime-access) once at startup, before any Wishbone workload. Even an application using all defaults must do this explicitly. This gives the application control of memory, measurement and checkpoint policy before a library or worker can begin work.

The process permits one successful setup. Validate the initial configuration and make the complete runtime available atomically. A failed attempt leaves no partial runtime and permits a corrected retry. Concurrent setup attempts must serialize. Once one succeeds, reject every other attempt, even with identical settings. No caller can replace or reset the runtime.

Preparing the configuration requires no runtime. Until setup succeeds, runtime lookup and workload requests, including object construction, numerical work and I/O, fail with `Configuration` before they have any effect. Neither access nor observation can start Wishbone. Check readiness at the public operation boundary, outside numerical loops.

All four layers, libraries and parallel workers share the same runtime. Ordinary calculations need no runtime argument. The process can execute independent operations concurrently. Dropping any or all handles leaves the runtime available until process exit.

Each object participates automatically. The runtime learns from the actual operations on each tensor and reuses compatible execution choices. It never invokes a caller's calculation for discovery, repeats an update for timing or requires a description of future steps. Execution plans stay internal. The [public interface](api/runtime.md#runtime-access) provides access, configuration and observation.

Release an object's active optimization state when its lifetime ends. Keep cumulative process totals and snapshots already taken. Bound the retained detail for completed objects so repeated creation and destruction of temporary results cannot grow the runtime history indefinitely.

## Collection modes

| Mode | What the runtime collects |
| --- | --- |
| Disabled | No operation timings, counters or trace events. |
| Summary (default) | Aggregate operation counts, elapsed times, failures, allocations, memory use, data movement, emulation and layout changes. |
| Trace | Summary statistics plus individual events with timestamps, operation dependencies, shapes, dtypes and execution details. |

Count a bulk operation once. Adding two tensors of one million elements each counts as one addition over one million elements. Timing each scalar addition inside that operation would distort the measurement.

Keep one set of process totals. Callers can filter by object and operation and compare snapshots without resetting another caller's counters. Collect a bounded trace or export it incrementally. Report any dropped events so a reader can tell when a trace is incomplete.

## Choosing a layout for one tensor

### Discovery

Keep a bounded profile for each active tensor in Summary and Trace modes. Associate it with the tensor's logical identity across moves and storage replacements. Attribute operations through views to the underlying tensor, retaining the access pattern. An independent copy starts its own history. Two tensors of identical type and shape can favor different layouts.

Count operations at the boundary of a numerical call. Distinguish how the tensor participates, including reads, writes and traversal along different axes. For example, multiplying $A x$ and $A^{\mathsf T} y$ can put different demands on the same matrix $A$. Record one call even if several workers execute it. Count each participating tensor once in its own profile without adding the call's duration repeatedly to the overall elapsed time.

Estimate frequencies from observed calls. With collection Disabled, retain known access requirements and reuse compatible choices. Required conversions still apply. Do not infer frequencies from unrecorded calls.

### Optimization

First exclude any layout that cannot support **all** known operations within the numerical contract and memory budget. Even a rare operation retains its compatibility requirements. For each remaining layout $L$, estimate the cost of one representative interval of the workload.

$$
C(L)=\sum_i f_i\,t_i(L), \qquad
L^*\in\underset{L\in\mathcal L_{\mathrm{compatible}}}{\arg\min}\ C(L).
$$

Here $f_i$ is the expected number of calls to operation $i$ in that interval. Each $t_i(L)$ estimates the recurring time per call with a compatible kernel, including recurring access and dispatch costs. Timing the current layout alone cannot establish the speed of an alternative.

A [named matrix layout](api/objects.md#matrix-layout) tells the planner which candidates to consider first. Favor the requested representation when choosing between equally suitable candidates for initial storage. Use measured costs and the current operation mix as they become available. Check the required [matrix properties](objects.md#matrix-properties) independently. A preference cannot establish a property or make an ineligible kernel usable.

For an optional change, compare projected savings over a conservative estimate of future reuse with the one-time cost of conversion and preparing new bindings. The application supplies no iteration count. Keep the current layout on a tie or when there is insufficient evidence of a net saving. When the current layout cannot serve a request, apply the [required conversion rules](storage.md#adapting-to-requests) immediately.

For example, consider these hypothetical costs per simulation step. Both layouts support both operations.

| Operation | Calls per step | Time per call in A | Time per call in B |
| --- | ---: | ---: | ---: |
| Row update | 90 | 1 µs | 2 µs |
| Column reduction | 10 | 20 µs | 4 µs |

Layout A has the faster row update, but its full step costs $90\times 1 + 10\times 20 = 290$ µs. Layout B costs $90\times 2 + 10\times 4 = 220$ µs per step. If changing from A to B costs 700 µs, ten steps exactly cover the change. Eleven steps give a projected net saving of 70 µs.

### Stable execution

Reuse the selected plan while the workload remains stable. A single rare call or a temporary lead in the counters must not trigger another conversion. A sustained change in the workload can justify reassessment. Keep the complete set of required capabilities even as the frequencies change.

Select the storage representation at runtime and dispatch to a routine compatible with the domain, dtype and layout before entering the numerical loop. Workers reuse that routine throughout the operation. Check all three before reusing a plan. Matching component precision alone cannot establish that a real multiplication routine handles complex multiplication. Keep profiling, layout selection and synchronization for storage changes outside the per-element loop.

A plan that relies on [symmetry or another property of the entries](objects.md#matrix-properties) depends on the current values. After an edit, discard any assumptions the operation cannot establish for the result, even if the layout stayed the same. Apply this rule to the owner when writing through a view. Before granting direct writable access, invalidate affected assumptions. A general kernel can run without scanning the matrix to rediscover its structure.

### Safe replacement

Collecting observations and replacing storage are separate actions. Reads can contribute to the profile while the representation is borrowed. An optional replacement waits until the owner has exclusive access and can confirm the plan still applies. A live view must remain valid.

The planner can decline an optional change before execution if its cost, feasibility or benefit is uncertain. If an attempted replacement fails, preserve the original representation and [return the error](api/README.md#failure-information) from the triggering operation before applying its update. This holds for optional and required replacements. Recording the failure in statistics is supplementary. See the [storage failure rules](storage.md#adapting-to-requests).

[Expansion for an edit](storage.md#expanding-structured-storage) is required when the current representation cannot express the result. Retain the ability to edit those entries independently. If later edits temporarily restore symmetry, repeating the same workload must not alternate between packed and expanded layouts.

### Matrix layout reselection

If breaking symmetry forced an expansion, keep a representation that supports independent writes to the two entries. Track this requirement on the underlying tensor even when the write goes through a view or statistics are disabled. While those writes recur, exclude layouts that would have to expand again. This applies even when the caller originally selected `PackedTriangle`. Regaining symmetry alone triggers neither repacking nor a search for another layout.

An explicit `select_layout` call signals a possible change of workload. Reconsider the candidates for the new preference, including ones previously ruled out by the past pattern of edits. Retain the recorded history and check the current data, access requirements, memory budget and [cost of conversion](#optimization). A later independent write must still work. If it forces expansion again, apply the same rule against repeated conversions.

When statistics are enabled, count a selection that leaves storage in place as a request with zero conversions. If a change takes place, attribute it to the selection. An attempted conversion follows the [same failure rules](#safe-replacement) as any other replacement.

## Investigating layout changes

Time `Runtime::setup` separately with an external timer. Take snapshots after setup and before the first numerical operation, after the workload stabilizes and after a representative interval of further steps. Use differences in counts and cumulative times to separate initial planning and conversion from recurring costs.

Report the [initial storage choice](storage.md#initial-selection) and its allocation cost separately. Count a layout change when a tensor moves from one representation to another. For example, starting directly in contiguous storage incurs no conversion. Expanding an existing uniform representation into a contiguous buffer incurs one.

The Summary API groups layout changes by triggering operation, access requirement, source layout and destination layout. For each group, report completed changes, bytes moved and total, mean, minimum and maximum duration. Report failed attempts and their cost separately. Keep summary memory use independent of the number of steps.

Sort by count to find frequent conversions, by total time to find the largest cumulative costs and by maximum duration to investigate individual stalls. Use Trace to follow one tensor by its logical identity across storage replacements.

### Checking the shared runtime

In a fresh process, try `Runtime::current()` and object creation before setup. Both must report `NotInitialized`. Reject an invalid configuration, confirm the runtime remains unavailable and retry with valid settings. Repeat setup with identical settings and then different settings. Both must report `AlreadyInitialized` and preserve the original policy, measurements and pending writes.

In another fresh process, race two valid setup calls with different checkpoint modes. Exactly one must succeed. Check that callers see the winner's complete configuration. Drop all handles and retrieve the same runtime again.

After setup, have two workers call through different libraries. Both must observe the same runtime and policy. Under Summary, one update from each worker must produce two updates in the process totals. Each target must reflect exactly one update. Dropping one caller's handle must leave the other caller's observations intact.

### Checking independent profiles

Use two tensors of the same shape and dtype. On the first, perform 99 row updates and one column reduction. On the second, reverse the counts. Check that each profile records its own counts, including when the calls use views. Verify that both operations remain available on both tensors.

Using the [hypothetical costs above](#optimization), the observed mix for the first tensor should favor A (119 µs versus 202 µs) and the second should favor B (398 µs versus 1,981 µs). For the 90-to-10 mix, verify that an existing layout A stays in place when the runtime projects ten more steps and conversion costs 700 µs.

### Checking that alternating operations reuse one layout

Consider an N × 3 position tensor. The particle update works across each row and the displacement measurement reduces each coordinate column. Wishbone selects a shared layout and kernels that can operate directly on it.

Repeat this check from both interleaved and separate-column storage. Once the runtime has selected the layout for the alternating workload, take a snapshot. Alternate the two operations for 100 more steps, then take another snapshot.

| Statistic for the position tensor | Expected difference between snapshots |
| --- | ---: |
| Particle updates | 100 |
| Displacement measurements | 100 |
| Layout changes | 0 |
| Bytes moved for layout conversion | 0 |

Check that both starting layouts produce results consistent with the same numerical contract. Record any initial conversion separately. Repeated full-tensor repacking is a layout selection defect even if the backend discards the copy after every call. Use Trace to identify the operation that triggered it.

### Checking symmetry changes

For this check, supply the [two-by-two matrix](objects.md#checking-a-matrix-edit) in a single packed triangle that must expand to support independent edits. Hold all other costs and requirements stable. Run the check for both `Automatic` and `PackedTriangle`.

1. Write $A_{12}=7$. Expect one expansion and $A_{21}=2$.
2. Take a statistics snapshot. Alternate $A_{12}=2$ and $A_{12}=7$ for 100 pairs, then restore $A_{12}=2$. Verify $A_{21}=2$ throughout. Expect zero further conversions and zero bytes moved for conversion.
3. Call `select_layout(PackedTriangle)`. Check that the planner reconsiders packing and preserves all four entries. With fixed cost estimates, cover both a profitable, compatible conversion and a case where retaining the layout costs less.
4. Repeat the edits after reselection. Even if the planner chose packed storage, only the first independent change can require expansion for this sequence.

## Kernel workspace

Measure [working blocks](storage.md#working-blocks) separately from layout changes. A kernel can pack blocks while recording zero layout conversions. Include allocation, packing and unpacking in the elapsed time of the operation and its recurring cost estimate. Do not add the breakdown to that total a second time.

Report cumulative bytes packed, peak live workspace across workers and packing time where observable. Reusing one buffer can keep peak memory low even when cumulative traffic is large. Mark unavailable measurements explicitly. A borrowed input view alone cannot establish that a backend used zero workspace.

## Serialization costs

For [native serialization](serialization.md), report the logical payload size, bytes reused from earlier snapshots, bytes transferred, payload bytes copied inside Wishbone and peak temporary memory. Identify the reason for each fallback from direct access. Track metadata preparation, validation, conversion, compression and transfer time separately where measurable. Include work performed by a deferred copy in the operation that actually incurs it.

Track [integrity verification](integrity.md) separately within serialization costs. Report bytes hashed, bytes whose prior verification was reused, time spent hashing and authenticating manifests, and failed checks. Reading bytes to compute a checksum incurs work even on a zero-copy path. Disabling statistics never disables integrity checks.

For [both checkpoint modes](serialization.md#checkpoint-completion), distinguish one-time setup, the pause until the simulation can continue and the time from submission to verified publication or failure. Include delays waiting for capacity in the simulation pause. Account for memory held across outstanding saves and record the outcome of each accepted submission once. Observing a completed result adds no second save.

Measure sustained checkpoint throughput through completion of the final write. Count only published checkpoints as successes. On restore, distinguish time to obtain a view from time through the first representative computation. A memory mapping can defer much of the input cost until that computation.

## Timing rules

- Include conversion time in the triggering operation's elapsed time. Report it separately as a breakdown. Adding the two counts the same time twice.
- Measure elapsed time for the whole interval independently. Concurrent operation timings can overlap, so their sum can exceed wall time.
- Benchmark Disabled, Summary and Trace on the same workload. Report preparation cost separately from sustained throughput, including any layout changes that recur during execution.
