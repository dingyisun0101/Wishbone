# Runtime statistics and layout selection

This contract specifies how operation frequencies must guide [Wishbone's automatic layout changes](../readme/layout.md). Standalone callers and NSwan share the [statistics interface](api/runtime.md#statistics). General adaptive layout planning remains [incomplete](implementation-plan.md#implementation-status).

## Lifetime and scope

The application must [start Wishbone](api/runtime.md#runtime-access) once before managed work. `Runtime::DEFAULT.start()?` installs the default policy. An application using only ordinary scalar arithmetic and declarative inputs can omit setup. Managed work requires explicit setup even with the defaults.

The process permits one successful setup. Validate the initial configuration and make the complete runtime available atomically. A failed attempt leaves no partial runtime and permits a corrected retry. Concurrent setup attempts must serialize. Once one succeeds, reject every other attempt, even with identical settings. No caller can replace or reset the runtime.

The [setup boundary](api/runtime.md#when-setup-is-required) separates data declarations from execution. Native inputs, wrapped components and index declarations are available without a runtime. Invalid declarations still report errors. An ordinary scalar step that observes no installed runtime executes once on the CPU. Once a runtime is installed, every subsequent scalar step uses the active policy. Explicit placement always requires setup. Neither access nor observation starts Wishbone.

A missing task scope, a rejected policy or an exhausted resource cannot select direct execution. The runtime checks readiness at the public operation boundary, outside numerical loops. Construction produces no operation event. Sampling via `Scalar::new(Random(...))` remains a managed request.

All four layers, libraries and parallel workers share the same runtime. Ordinary calculations need no runtime argument. The process can execute independent operations concurrently. Dropping any or all handles leaves the runtime available until process exit.

Each object participates automatically. The runtime learns from the actual operations on each tensor and reuses compatible execution choices. It never generates extra calculations for discovery, repeats an update for timing or requires a description of future steps. Execution plans stay internal. The [public interface](api/runtime.md#runtime-access) provides access, configuration and observation.

Release an object's active optimization state when its lifetime ends. Keep cumulative process totals and snapshots already taken. Bound the retained detail for completed objects so repeated creation and destruction of temporary results cannot grow the runtime history indefinitely.

## Runtime module contract

One process runtime coordinates numerical work, storage changes and serialization under a shared memory budget. The [planner](#planner-module-contract) supplies eligible plans and their resource needs. The runtime checks capacity before starting work and accounts for reservations across concurrent calls.

The internal modules have separate responsibilities.

- [Management](../../src/runtime/management.rs) installs the process policy, resources and worker pool. A policy change updates the observer before publishing a new revision. Reading the usual cached policy never acquires the history lock.
- [Execution](../../src/runtime/execution.rs) admits the request, invokes the selected operation once and returns its result or error. Disabling observation leaves resource admission in place.
- [Logging](../../src/runtime/logging.rs) classifies each outcome and filters it before publication. The threshold does not disable learning or change error propagation.
- [Tracking](../../src/runtime/tracking.rs) collects kernel flags, timing and layout changes on the executing thread. Nested requests restore the surrounding context even during unwinding. [Statistics](../../src/runtime/statistics.rs) publishes completed observations and provides consistent snapshots. [Reports](../../src/runtime/report.rs) read those snapshots.
- [Identity](../../src/runtime/identity.rs) retains the active owner's [schedule profiles](../../src/runtime/exploration.rs) and retires its observations when the last owner disappears.

The runtime starts the compact worker team on demand from the main worker pool. A caller pinned to one core after setup therefore cannot confine the entire team to its current core. Both teams share the same admission budget.

### Temporary memory pressure

Compare the request's peak additional memory with the budget remaining after live allocations and existing reservations. Include the result, workspace, overlapping buffers during conversion and any private copies needed to protect snapshots. Count shared allocations once. A buffer still needed by another owner stays live even after an operation releases its reference.

1. **Proceed** when a compatible plan fits. Reserve the required capacity atomically so competing requests cannot spend it twice. Skip an optional trial or layout change if it alone would cause a wait.
2. **Wait automatically** if capacity is temporarily occupied and already running work can independently release enough memory. Leave the workers, locks and memory needed for that work available. Recheck capacity and eligibility when outstanding work releases resources, finishes or fails. Start the requested operation once, only after capacity is secured.
3. **Return [`Resources`](api/README.md#failure-information) immediately** when no eligible plan can fit after those releases, or when the runtime cannot establish independent progress. Never count on a caller dropping a live object, a later configuration change or work that depends on the waiting call. Preserve the destination and any existing snapshots. Other errors, including incompatible borrows, retain their own categories.

Large sparse matrix products can retain compressed rows for the original operator and its transpose. Each orientation reserves space for one 32-bit offset per row plus an end offset, one 32-bit column per stored coefficient and the typed coefficients. The CPU prepares only the orientations used with directly aligned, finite, dense vectors of native floating-point components. The large-operator path starts at 8,192 stored entries. For 1,024 through 8,191 entries a repeated shape and orientation can earn a plan. The traffic estimate counts reading the coordinate list and writing compressed rows once, then reading the rows per use. Projected uses follow the observed count capped at 256. The projected cost times 1.08 must be below the coordinate cost. Both paths require at most four rows per stored entry and dimensions that fit signed 32-bit indices. Changing the coefficients clears both histories. This is a traffic heuristic, with timing still dependent on the host. The CUDA adapter can upload the same rows. A sparse owner keeps its canonical entries throughout.

For real F32 and F64 the CPU also looks for rows that reuse a fixed set of weights at the same column displacements. Each orientation verifies its own pattern once, including the bits of every coefficient. A matching interior can be processed with SIMD across output rows. Other rows retain the ordinary compressed calculation. In both cases each row starts at positive zero and takes its terms in increasing column order. Only the bounds of a qualifying interval are cached. Edits drop the bounds with the row plan.

The runtime charges these optional plans to numerical workspace. Preparation requires spare room for the output. A request that needs more memory can evict the plans and wait for any active readers to finish. An evicted plan is eligible again when the RAM budget minus live allocations grows. A writable borrow of the sparse entries drops both plans. The coordinate implementation remains available on the CPU when a plan cannot fit. The memory returned by `runtime.memory_usage()` includes the plans. The owner's storage description reports its canonical payload separately.

Dense private copies, pointwise results, sparse growth, view materialization for snapshots and encoded regions reserve capacity before creating their buffers. Dense SIMD kernels can reserve a padded tail when it fits immediately. A tight budget uses an exact-length output. A sparse product that cannot reserve an output while holding a cached row plan releases the plan and uses the coordinate path. A compatible dense region shares its existing charge. An encoded region holds its own charge until its last handle is dropped, including handles retained outside the snapshot. External region bytes, caller allocations before handoff and control metadata are outside the numerical budget. The budget does not bound process RSS.

A [serialization request](api/datasets.md#serialization) can wait for workspace held by an independently progressing operation. After it returns, buffers retained by the caller remain live. The runtime cannot rely on a file write completing, a remote service responding or the caller dropping a snapshot to meet a memory reservation.

For requests meeting the threshold in `Collection::SUMMARY` and `Collection::TRACE`, report aggregate memory wait time by operation, including waits that end in failure. `Collection::TRACE` also records individual waits. Include that time once in elapsed time. Exclude capacity waits from kernel timing comparisons. `Collection::DISABLED` keeps the same waiting and failure behavior without recording timings.

The runtime can retain up to two reusable vectors from completed dense outputs. Its bytes stay live while any owner or snapshot refers to the data. When the last reference goes away, the runtime can transfer that charge to reclaimable workspace. The next compatible output of the same scalar type and length must overwrite every entry before publication. Reuse starts with fresh finiteness and device generation metadata. Memory pressure can release both vectors immediately.

## Collection modes

[Severity](api/runtime.md#logging-threshold) determines which completed requests enter the log. Collection determines the form of retained data. Both settings are read at admission. Successful requests below the minimum contribute no calls, elapsed time, bytes or trace events. An error on an observed request is always critical and propagates directly, even with logging off. No diagnostic changes the mathematical result, the memory limit or the choice of a legal kernel.

`CRITICAL` is the default. Use `IMPORTANT` when debugging waits, conversions, trials and emulation. Use `NORMAL` to retain all requests for profiling and the complete accounting checks below. Internal observations for layout and placement remain available at every severity when collection is enabled. Changing severity leaves earlier observations intact.

| Mode | What the runtime collects |
| --- | --- |
| `Collection::DISABLED` | No operation timings, counters or trace events. |
| `Collection::SUMMARY` (default) | Aggregate operation counts, elapsed times, failures, allocations, memory use, data movement, emulation and layout changes. |
| `Collection::TRACE` | Aggregate statistics plus bounded, severity-labelled events with timing, object, dtype and execution details. |

Count a bulk operation once. Adding two tensors of one million elements each counts as one addition over one million elements. Timing each scalar addition inside that operation would distort the measurement.

Keep one set of process totals. Callers can filter by object and operation and compare snapshots without resetting another caller's counters. Collect a bounded trace or export it incrementally. Report any dropped events so a reader can tell when a trace is incomplete.

## Planned CPU scheduling and allocation logging

This section defines the next scheduler. Wishbone 0.0.6 [fixes CPU capacity at startup](api/runtime.md#configuration).

Thread counts remain optional. The runtime chooses how many workers each operation can use profitably within the current budget. Explicit `parallel::join` and `parallel::map` groups share that budget with nested operations. Excess tasks wait or run in sequence. A waiting parent must allow its children to make progress. An impossible reservation returns a capacity error. Preserve input order for mapped results and the requested reproducibility policy.

Only the resource owner can raise the authorized ceiling. Within that ceiling, the active limit can grow or shrink during execution. On a reduction, restrict new admissions immediately and let existing work finish safely. The owner can reclaim the released capacity once the reduction takes effect.

### Allocation events

Apply the existing [logging threshold](api/runtime.md#logging-threshold) and [collection mode](#collection-modes) to each allocation decision. Keep the current limit available to callers even with logging disabled.

| Severity | What to record |
| --- | --- |
| `IMPORTANT` | A successful increase or decrease in allocated capacity, whether automatic or requested by the owner. |
| `CRITICAL` | A rejected change, including the reason. Return the error directly and leave the allocation unchanged. |
| `NORMAL` | Ordinary operation timing and worker participation. Choosing fewer workers for a small calculation leaves the allocation unchanged. |

Count each allocation outcome once in a separate summary so resizing cannot inflate mathematical operation counts. In a bounded trace, include the affected runtime or grant, resource and unit, initiator, reason, previous limit, requested limit, resulting limit, request time and completion time. For a deferred reduction, completion is when capacity becomes available for reassignment. A rejected request has no effective change.

For example, reducing a grant from eight workers to four while six are busy records one change when the excess workers finish. The timestamps show how long the owner waited. A subsequent operation using two workers under that four-worker limit produces no allocation change.

## Planner module contract

The planner chooses a layout and a compatible [kernel](backends.md#kernels-module-contract) for each operation using verified input properties, access requirements, numerical policy, resource limits and the runtime's observations. It returns a reusable plan with the conditions for reuse. Storage performs any required conversion. The runtime schedules the operation and accounts for its costs.

### Bounded active exploration

The CPU implementation compares a single contiguous pass and parallel blocks for exclusive dense floating-point updates of 32,768 through 262,144 entries. The owner keeps up to 16 profiles, separating operation, scalar versus array operands, extent, dtype, component count and worker count. Eight observed executions establish a baseline. The extra time allowance is twice the fastest baseline time. Each of at most two trials reserves one baseline time before execution. Both trials must improve on the fastest baseline by more than 15% to adopt the serial pass. Record the trial count in `trials` and cumulative excess time in `trial_cost`. The bitwise policy disables this comparison. On GPU, repeated products and reductions retain separate reuse estimates for up to 32 recent input and operation combinations per device. These estimates may affect placement without changing storage.

For a new set of inputs the runtime normally charges the full upload to one use. It can estimate a longer series when the last three distinct sets of inputs on the device have the same operation, component format, extents and affine regions, each observed at least 32 times. It uses the shortest of the three lengths, capped at 256 calls, as additional evidence for placement. A short series or a change in those descriptors interrupts this prediction. An estimate never supplies a resident input. Each dispatch still checks the actual generation and charges every missing upload. A write invalidates the old generation. This prediction can cost an unnecessary upload if the next series ends early. The mandatory first-use measurements include that cost.

When comparable requests recur in `Collection::SUMMARY` or `Collection::TRACE` mode, the planner may choose a promising alternative kernel for one of those requests. That kernel performs the requested work exactly once. Its result or [error](api/README.md#failure-information) goes directly to the caller. Never run a second kernel to compare answers, repeat a failed step or issue synthetic work in the application. `Collection::DISABLED` collection and fixed benchmark plans perform no exploration.

1. **Filter first.** A candidate must already meet the operation's correctness, destination, access, memory and [reproducibility](backends.md#thread-independent-bitwise-reproducibility) requirements. Explore only kernels compatible with the current representation. Never convert or repack the entire tensor just to time an alternative.
2. **Bound the cost.** Before exploring, set a hard cap on trial count and a budget for projected extra time for the recurring workload. Base the time allowance on measured work with the current plan. Reserve a trial and its conservative cost estimate before dispatch, including setup and workspace preparation. Skip the trial if costs cannot be estimated credibly or either limit would be exceeded. Concurrent requests share the limits.
3. **Account for the outcome.** Count the request once. Each trial consumes one slot. Replace its time reservation with the extra preparation cost plus any excess execution time over the comparable baseline. Count each cost once, including on failure. An unexpectedly slow kernel can exceed its estimate. Finish the request, account for the full cost and stop further trials when either limit is spent. The limits control admission to exploration and provide no wall-clock deadline for a running call.
4. **Settle on a plan.** Compare recurring costs for similar shapes, access patterns, types, worker counts and numerical policies. Adopt an alternative only when the expected savings justify its costs. Keep the existing choice on a tie or inconclusive evidence. Stop when the evidence resolves the choice or the budget runs out. A stable workload gets no fresh trials merely because time passed. Reconsider after a material change in workload or execution conditions.

[Required layout changes](storage.md#adapting-to-requests) and replacement of an ineligible kernel always take precedence. The exploration limits apply only to optional trials.

## Choosing a layout for one tensor

### Discovery

Keep a bounded profile for each active tensor in `Collection::SUMMARY` and `Collection::TRACE` modes. Associate it with the tensor's logical identity across moves and storage replacements. Attribute operations through views to the underlying tensor, retaining the access pattern. A [`NEW_OBJ` result](api/README.md#where-a-result-goes) starts its own history. Two tensors of identical type and shape can favor different layouts.

After a `SAME_OBJ` dtype conversion, keep the tensor's history and distinguish observations made at each dtype. Recheck kernel eligibility, storage requirements and cost estimates for the new dtype before reusing a plan.

Count operations at the boundary of a numerical call. Distinguish how the tensor participates, including reads, writes and traversal along different axes. For example, multiplying $A x$ and $A^{\mathsf T} y$ can put different demands on the same matrix $A$. Record one call even if several workers execute it. Count each participating tensor once in its own profile without adding the call's duration repeatedly to the overall elapsed time.

Estimate frequencies from observed calls. With `Collection::DISABLED`, retain known access requirements and reuse compatible choices. Required conversions still apply. Do not infer frequencies from unrecorded calls.

### Optimization

First exclude any layout that cannot support **all** known operations within the numerical contract and memory budget. Even a rare operation retains its compatibility requirements. For each remaining layout $L$, estimate the cost of one representative interval of the workload.

$$
C(L)=\sum_i f_i\,t_i(L), \qquad
L^*\in\underset{L\in\mathcal L_{\mathrm{compatible}}}{\arg\min}\ C(L).
$$

Here $f_i$ is the expected number of calls to operation $i$ in that interval. Each $t_i(L)$ estimates the recurring time per call with a compatible kernel, including recurring access and dispatch costs. Timing the current layout alone cannot establish the speed of an alternative.

The [matrix properties](objects.md#matrix-properties) established for the current values can make specialized kernels or encodings eligible. The planner chooses among all eligible layouts automatically, including dense storage for a declared symmetric matrix. The same workload and verified facts should lead to the same choices whether a fact came from a declaration or a calculation.

For an optional change, compare projected savings over a conservative estimate of future reuse with the one-time cost of conversion and preparing new bindings. The application supplies no iteration count. Keep the current layout on a tie or when there is insufficient evidence of a net saving. When the current layout cannot serve a request, apply the [required conversion rules](storage.md#adapting-to-requests) immediately.

For example, consider these hypothetical costs per simulation step. Both layouts support both operations.

| Operation | Calls per step | Time per call in A | Time per call in B |
| --- | ---: | ---: | ---: |
| Row update | 90 | 1 µs | 2 µs |
| Column reduction | 10 | 20 µs | 4 µs |

Layout A has the faster row update, but its full step costs $90\times 1 + 10\times 20 = 290$ µs. Layout B costs $90\times 2 + 10\times 4 = 220$ µs per step. If changing from A to B costs 700 µs, ten steps exactly cover the change. Eleven steps give a projected net saving of 70 µs.

### Stable execution

Reuse the selected plan while the workload remains stable. A single rare call or a temporary lead in the counters must not trigger another conversion. A sustained change in the workload can justify reassessment. Keep the complete set of required capabilities even as the frequencies change.

Select the storage representation at runtime and dispatch to a routine compatible with the domain, dtype and layout before entering the numerical loop. Workers reuse that routine throughout the operation. Before reusing a plan, recheck these conditions and the active numerical policy. Under [bitwise reproducibility](backends.md#thread-independent-bitwise-reproducibility), a change in worker count must preserve the result bits even if the planner selects a different kernel. Matching component precision alone cannot establish that a real multiplication routine handles complex multiplication. Keep profiling, layout selection and synchronization for storage changes outside the per-element loop.

A plan that relies on [symmetry or another property of the entries](objects.md#matrix-properties) depends on the current values. After an edit, discard any assumptions the operation cannot establish for the result, even if the layout stayed the same. Apply this rule to the owner when writing through a view. Before granting direct writable access, invalidate affected assumptions. A general kernel can run without scanning the matrix to rediscover its structure.

### Safe replacement

Collecting observations and replacing storage are separate actions. Reads can contribute to the profile while the representation is borrowed. An optional replacement waits until the owner has exclusive access and can confirm the plan still applies. A live view must remain valid.

The planner can decline an optional change before execution if its cost, feasibility or benefit is uncertain. If an attempted replacement fails, preserve the original representation and [return the error](api/README.md#failure-information) from the triggering operation before applying its update. This holds for optional and required replacements. Recording the failure in statistics is supplementary. See the [storage failure rules](storage.md#adapting-to-requests).

[Expansion for an edit](storage.md#expanding-structured-storage) is required when the current representation cannot express the result. Retain the ability to edit those entries independently. If later edits temporarily restore symmetry, repeating the same workload must not alternate between packed and expanded layouts.

### Independent matrix edits

If breaking symmetry forced an expansion, keep support for independent writes to the two entries. Track this requirement on the underlying tensor even when the write goes through a view or statistics are disabled. While those writes recur, exclude layouts that would have to expand again.

Restoring symmetry or [declaring it again](api/objects.md#declaring-matrix-properties) does not reset the operation history or request a conversion. A declaration can allow a specialized kernel to run on the existing buffer. Reconsider packing only when a sustained change in workload justifies the [conversion cost](#optimization) and the resulting layout supports the known operations. Count a layout change only when storage actually changes.

## Investigating layout changes

Time `config.start()` or `config.start_managed()` separately with an external timer. Take snapshots after setup and before the first numerical operation, after the workload stabilizes and after a representative interval of further steps. Use differences in counts and cumulative times to separate initial planning and conversion from recurring costs.

Report the [initial storage choice](storage.md#initial-selection) and its allocation cost separately. Count a layout change when a tensor moves from one representation to another. For example, starting directly in contiguous storage incurs no conversion. Expanding an existing uniform representation into a contiguous buffer incurs one.

The summary report groups layout changes by triggering operation, access requirement, source layout and destination layout. For each group, report completed changes, bytes moved and total, mean, minimum and maximum duration. Report failed attempts and their cost separately. Keep summary memory use independent of the number of steps.

Sort by count to find frequent conversions, by total time to find the largest cumulative costs and by maximum duration to investigate individual stalls. Use `Collection::TRACE` to follow one tensor by its logical identity across storage replacements.

### Checking the shared runtime

In a fresh process, construct scalar inputs and labelled axes. Check scalar arithmetic and conversion. Confirm that `Runtime::current()`, explicit placement and tensor allocation still report `NotInitialized`. Reuse the values and axes after startup and check that measurements begin with the first managed operation. Reject an invalid configuration, confirm the runtime remains unavailable and retry with valid settings. Repeat setup with identical settings and then different settings. Both must report `AlreadyInitialized` and preserve the original policy, measurements and ongoing operations.

In another fresh process, race two valid setup calls with different statistics modes. Exactly one must succeed. Check that callers see the winner's complete configuration. Drop all handles and retrieve the same runtime again.

After setup, have two workers call through different libraries. Both must observe the same runtime and policy. Under `Collection::SUMMARY` with `NORMAL`, one update from each worker must produce two updates in the process totals. Each target must reflect exactly one update. Dropping one caller's handle must leave the other caller's observations intact.

### Checking temporary memory pressure

Use controlled reservations and a clock in the test fixture. These quantities describe memory accounting and require no large allocations.

| Case under an 8 GiB budget | Expected outcome |
| --- | --- |
| A concurrent encoding operation holds 3 GiB of temporary workspace. A calculation needs 6 GiB more. No other bytes are charged. | Wait. After encoding releases its workspace, run the calculation once. If capacity was unavailable for 5 ms, report 5 ms of waiting on the calculation. |
| A snapshot held by the application retains 3 GiB after encoding. The calculation still needs 6 GiB more. | Return `Resources` immediately. Releasing the temporary workspace cannot free the retained data. |
| A request needs 9 GiB even after all temporary work finishes. | Return `Resources` immediately without waiting or mutating data. |
| Two competing calculations each need 6 GiB of temporary workspace. | Only one can reserve it at a time. The other waits if the first can finish independently. |
| Releasing enough memory requires the waiting call itself to run. | Return `Resources` without entering a circular wait. |

Repeat the first case with encoding failing and releasing its workspace. Verify that the serialization call returns its error directly and the waiting calculation completes independently. Repeat with collection disabled to check that measurement never controls progress.

### Checking independent profiles

Use two tensors of the same shape and dtype. On the first, perform 99 row updates and one column reduction. On the second, reverse the counts. Check that each profile records its own counts, including when the calls use views. Verify that both operations remain available on both tensors.

Using the [hypothetical costs above](#optimization), the observed mix for the first tensor should favor A (119 µs versus 202 µs) and the second should favor B (398 µs versus 1,981 µs). For the 90-to-10 mix, verify that an existing layout A stays in place when the runtime projects ten more steps and conversion costs 700 µs.

### Checking bounded exploration

Start each case with a measured baseline for a recurring operation and two kernels on the same layout. Use controlled timings and limits for these checks. The example numbers are test inputs only.

- With two trials and 10 µs of extra time available, admit a trial estimated to cost 6 µs extra. While it is in flight, a second request needing another 6 µs must use the current plan. If the first trial costs 12 µs extra, record the overrun and admit no more trials for the stable workload.
- Allow two trials with ample time but inconclusive results. Verify that all subsequent calls for the stable workload reuse the existing plan. In another trial sequence, supply clear evidence of a faster eligible kernel and verify that it becomes the stable choice.
- For a single `SAME_OBJ` scaling request, double an entry initially equal to 3. Expect 6, one execution and no layout conversion. Inject a failing candidate on a separate request. Expect the original error, the unchanged entry and no second execution.
- Verify that no trials run with collection disabled or a fixed benchmark plan. Exclude any candidate that violates the active bitwise policy or requires a layout conversion. Required conversions must still work.

### Checking that alternating operations reuse one layout

Consider an N × 3 position tensor. The particle update works across each row and the displacement measurement reduces each coordinate column. Wishbone selects a shared layout and kernels that can operate directly on it.

Repeat this check from both interleaved and separate-column storage. Once the runtime has selected the layout for the alternating workload, take a snapshot. Alternate the two operations for 100 more steps, then take another snapshot.

| Statistic for the position tensor | Expected difference between snapshots |
| --- | ---: |
| Particle updates | 100 |
| Displacement measurements | 100 |
| Layout changes | 0 |
| Bytes moved for layout conversion | 0 |

Check that both starting layouts produce results consistent with the same numerical contract. Record any initial conversion separately. Repeated full-tensor repacking is a layout selection defect even if the backend discards the copy after every call. Use `Collection::TRACE` with `IMPORTANT` or `NORMAL` to identify the operation that triggered it.

### Checking symmetry changes

Use an internal fixture for the [two-by-two matrix](objects.md#checking-a-matrix-edit) with a packed triangle that must expand to support independent edits. Keep other costs and requirements stable. Repeat for the `Property::GENERAL` and `Property::SYMMETRIC` declarations.

1. Write $A_{12}=7$. Expect one expansion and $A_{21}=2$. No symmetry declaration remains active.
2. Take a statistics snapshot. Alternate $A_{12}=2$ and $A_{12}=7$ for 100 pairs. In a second trial, explicitly declare `Property::SYMMETRIC` after each write of 2. The declaration must succeed and the subsequent write of 7 must still succeed.
3. Verify $A_{21}=2$ throughout. Expect zero further conversions and zero bytes moved for conversion in both trials. Check the same logical results with statistics disabled.
4. Repeat from a full buffer. Expect the same declarations and values with no expansion.

## Kernel workspace

Measure [working blocks](storage.md#working-blocks) separately from layout changes. A kernel can pack blocks while recording zero layout conversions. Include allocation, packing and unpacking in the elapsed time of the operation and its recurring cost estimate. Do not add the breakdown to that total a second time.

Report cumulative bytes packed, peak live workspace across workers and packing time where observable. Reusing one buffer can keep peak memory low even when cumulative traffic is large. Mark unavailable measurements explicitly. A borrowed input view alone cannot establish that a backend used zero workspace.

## Serialization costs

For [native serialization](serialization.md), report logical and encoded sizes, reuse of earlier immutable regions, payload bytes copied inside Wishbone, retained memory and peak temporary memory. Measure encoding and decoding separately. Account for deferred copies in the operation that incurs them.

Track [integrity checking](integrity.md) within conversion costs. Report bytes hashed, reuse of verified regions, hashing and verification time and failed checks. Zero-copy paths still perform integrity checks, even with statistics disabled.

Measure from the conversion request through the return of a complete snapshot or reconstructed objects. Separate one-time setup, time waiting for memory and recurring work. Record the first computation after deserialization separately to expose deferred costs. Exclude transfers, external queues and persistence latency.

## Timing rules

- Include conversion time in the triggering operation's elapsed time. Report it separately as a breakdown. Adding the two counts the same time twice.
- Measure elapsed time for the whole interval independently. Concurrent operation timings can overlap, so their sum can exceed wall time.
- Benchmark `Collection::DISABLED`, `Collection::SUMMARY` and `Collection::TRACE` on the same workload. Report preparation cost separately from sustained throughput, including any layout changes that recur during execution.
