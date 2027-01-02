# Execution and observation

[Wishbone contracts](../README.md) · [Public API](README.md)

[Imports](imports.md) · Default startup needs only `Runtime` from the prelude. Add `wishbone::runtime::*` for configuration and [explicit diagnostics](imports.md#explicit-specialist-imports) when naming individual event types. Each setup example below starts a separate process.

The application explicitly sets up [one runtime per process](../runtime.md#lifetime-and-scope) before requesting managed execution. Libraries and workers then share it automatically. Concurrent startup attempts take turns validating and acquiring resources, so only the winning configuration creates a lasting worker pool and device allocation. A failed attempt releases its resources and permits a retry. Ordinary calculations execute immediately without a runtime argument.

The optional [prepared execution path](realtime.md) uses this same runtime and its resource limits. One application can use ordinary operations during setup and a fixed formula inside a host-controlled loop. Prepared steps have their own counters and bypass the per-operation observation policy.

## When setup is required

| Request | Before setup | After setup |
| --- | --- | --- |
| `scalar!`, typed component assembly and inspection | Direct value | Direct value |
| Index sets, axes, mappings, attribute keys, uniform grid and Cartesian declarations | Validate locally | Validate locally |
| Ordinary scalar arithmetic and explicit dtype conversion without placement | Direct CPU execution | Apply the active execution policy and record eligible events |
| Explicit `execute_on`, including `CPU` and `AUTOMATIC` | `NotInitialized` | Honor the requested placement or report an error |
| Managed numerical storage, random sampling, serialization and reports | Require setup | Enforce applicable resource and task limits |

No operation starts a runtime implicitly. Values keep their type and identity across startup. Earlier operations are never replayed or added to a report. With `start_managed`, arithmetic must run inside an admitted scope. The absence of a grant cannot restore the pre-start path. Logging thresholds have no effect on these rules.

## Runtime access

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `config.start()` | — | Install this policy once and return its `RuntimeOwner`. |
| `config.start_managed()` | — | Install the policy once and return its `RuntimeOwner`. Managed work requires a grant. |
| `Runtime::current()` | — | Borrow access through a read-only `RuntimeView`. A managed caller must enter a task grant first. |
| `owner.configure` | Complete `RuntimeConfig` | Apply the requested process-wide settings together or report an error and preserve the previous policy. |
| `statistics` | — | Return a read-only snapshot of cumulative measurements, effective policy and observation point. |

To use the defaults, call `let runtime = Runtime::DEFAULT.start()?;`. `Runtime::DEFAULT` is an uninstalled policy value. A library that needs a handle uses `Runtime::current()?`. Keep the owner handle if the application needs to change policy, resize a worker allocation or grant resources. Libraries using a view can inspect active limits, device usage and statistics. They cannot recover owner authority.

Missing setup and duplicate setup are `Configuration` errors with distinct reasons, `NotInitialized` and `AlreadyInitialized`. Invalid initial settings leave the application free to retry. Once setup succeeds, repeating it cannot change policy, clear measurements or disturb ongoing operations.

Wishbone manages planning, reuse and shutdown. In `Collection::SUMMARY` and `Collection::TRACE` modes the planner may [try an eligible alternative](../runtime.md#bounded-active-exploration) on a recurring request. Each request runs once and returns its own result or error. `Collection::DISABLED` turns off these trials. No caller action is needed to manage exploration. An unsupported request fails at the affected operation before it changes the target. Earlier successful steps retain their [usual effects](README.md#where-a-result-goes).

### Managed task grants

The host installs `start_managed()` once. The scheduler owns admission, retries, storage and publication. Wishbone reserves numerical resources through `host.grant(config, guard)?` and applies the task policy inside `scope.run(...)`. Use a fresh grant for each independent task. A clone of the scope shares its reservation and observation history. Nested execution can reuse the same grant. Entering another grant inside a running task returns an error.

A grant without a CPU request reserves one worker. Set its initial width explicitly to reserve capacity for parallel work. The host sets the GPU unit and device memory ceilings. A task can request one exclusive device from that allocation. `scope.device()` identifies the reservation. Verify actual [mixed execution](../../readme/performance.md#verify-mixed-execution) using successful calls to the requested operations. A task that only acquires a device has no recorded GPU work.

Returning an error or unwinding restores the previous execution context. The reservation and its guard live until the last owner releases them, including any retained numerical storage. A statistics snapshot can outlive the scope without retaining its resources.

### Configuration

The defaults are automatic selection, `Collection::SUMMARY` and a minimum severity of `CRITICAL`. Choose `Collection::DISABLED` to turn off statistics or `Collection::TRACE` for a bounded history of events. Configuration also covers the memory budget and numerical reproducibility.

Bitwise reproducibility is opt-in. By default Wishbone optimizes for sustained performance within the requested numerical contract. With [thread-independent bitwise reproducibility](../backends.md#thread-independent-bitwise-reproducibility) enabled, identical logical inputs and operations under the same numerical settings, hardware and software build must produce identical result bits even when the worker count or schedule changes. If the operation cannot meet that policy, it returns `Unsupported` before modifying the destination.

The application supplies its initial policy in `RuntimeConfig`. For a later change, start from `runtime.statistics().config()` and pass the updated configuration to `owner.configure(...)`. The [current implementation](../../../src/runtime/management.rs) fixes the CPU ceiling, GPU allocation and per-device VRAM ceiling at startup. Use `resize` to change the active CPU limit within that ceiling. The numerical RAM budget can change subject to outstanding reservations. A successful change applies to subsequent operations and leaves work already in progress under its original settings. Check any reused execution choice against the current policy. Reading statistics never changes policy.

### Logging threshold

`RuntimeConfig::log_from` sets the minimum severity. Both summaries and traces include the selected level and every higher level. Choose the threshold independently of how much detail to retain.

| Minimum | Requests recorded | Typical use |
| --- | --- | --- |
| `CRITICAL` (default) | Requests that return an error | Ordinary workloads |
| `IMPORTANT` | Critical requests plus successful worker allocation changes, layout changes, memory waits, kernel trials and emulated arithmetic | Investigate conversions, resource pressure and backend behavior |
| `NORMAL` | All observed requests | Count operations or profile elapsed time |

The setting is available as `RuntimeConfig::minimum_severity`. For each summary, `Record::important` counts important requests and `Record::failures` counts critical ones. Subtract both from `Record::calls` to obtain the normal count. Each retained trace event has a `severity` of type `Severity`. A failed request has one critical outcome even if it also waited for memory. The caller still receives its error when collection is disabled. Selecting `TRACE` keeps the current threshold. Selecting `DISABLED` suppresses every observation.

```rust
use wishbone::{prelude::*, runtime::*};

let runtime = Runtime::DEFAULT.log_from(IMPORTANT).collect(TRACE).start()?;
let policy = runtime.statistics().config();
runtime.configure(policy.log_from(NORMAL))?;
let start = runtime.statistics();
// Run the workload here.
let interval = runtime.statistics().since(&start)?;
runtime.configure(policy.log_from(CRITICAL))?;
```

A restricted threshold makes `Statistics::incomplete()` true for the affected interval. Filtered calls never consume trace capacity or increment `dropped()`. A later change cannot recover omitted calls. To obtain a complete interval, select `NORMAL` before taking its first snapshot.

### Placement and limits

```rust
use wishbone::{prelude::*, runtime::*};

let runtime = Runtime::DEFAULT
    .execute_on(AUTOMATIC)
    .limit(CPU, threads(4))
    .limit(RAM, gib(2))
    .collect(SUMMARY)
    .bitwise(true)
    .start()?;
```

Set a CPU limit using `threads(n)` or `percent(n)` of the available logical processors. Rounding a percentage down to zero is an error. The shared worker allocation admits serial numerical requests and reserves additional permits before a parallel dispatch. Automatic sizing uses the smaller of the visible CPU count and the Rayon width at setup. Use `bytes`, `mib`, `gib` or `percent` of physical system memory for the RAM budget. The budget covers [tracked numerical allocations](../runtime.md#temporary-memory-pressure). Enforce a whole-process resident memory limit separately when needed.

Use `GPU` for required accelerator execution and `Execution::device(handle)` for a particular device from `Runtime::devices()?`. The selection `(&x).result_in(NEW_OBJ).execute_on(CPU)` is local to the subsequent steps of that chain. It leaves the global policy, object identity and resource ceilings unchanged. A required unavailable backend returns an error. Use `AUTOMATIC` to permit eligible alternatives.

`limit(GPU, devices(n))` caps device count. `limit(GPU, units(n))` or `limit(GPU, percent(n))` bounds streaming multiprocessors per device. `limit(VRAM, per_device(gib(n)))` or `limit(VRAM, percent(n))` caps numerical memory on each device. Accelerator limits require a compatible backend. Processor and VRAM ceilings are fixed at startup. To adjust observation or host memory during a calculation, start from the effective configuration returned by `runtime.statistics().config()`.

With several admitted GPUs, simultaneous calls that require `GPU` use the device with the fewest outstanding required calls. Ties favor the first device. The runtime excludes devices with a smaller numerical memory allowance than the first device, unless you select one explicitly. Bitwise execution keeps unpinned calls on the first device. A specific `Execution::device(handle)` always stays on that device. Each step runs on one device. Automatic placement currently considers the CPU and the first admitted GPU.

### CUDA execution

Enable the `cuda` feature for NVIDIA devices. See [setup and verification](../../readme/cuda/setup.md) for a complete example. The backend loads the driver at run time. Make NVRTC available for compiled kernels, cuBLAS for dense products, cuSPARSE for sparse matrix–vector products and cuFFT for full complex Fourier transforms. The CUDA libraries and their dependencies must be discoverable through the system loader. To qualify a host, run `cargo test --locked --features cuda --test cuda --test cuda_driver --test local --test domains --test value_math --test initialization --test random -- --ignored --test-threads=1`. These tests need a device that supports a partition of at most 70% of its streaming multiprocessors.

```rust
let rt = Runtime::DEFAULT
    .execute_on(GPU)
    .limit(CPU, threads(4))
    .limit(GPU, devices(1))
    .limit(GPU, percent(70))
    .limit(VRAM, per_device(gib(8)))
    .limit(RAM, gib(8))
    .collect(TRACE)
    .log_from(NORMAL)
    .start()?;
let devices = rt.gpu_usage()?;
let product = (&a)
    .result_in(NEW_OBJ)
    .matrix_multiplication(&b, Pairing::ALIGNED)?
    .finish();
```

`gpu_usage()` reports each admitted device, actual unit count, numerical capacity and retained allocation. Hardware partition sizes can force a lower unit count. Startup fails if no partition fits a requested limit. Numerical workspace includes operands, results and explicit library scratch. Driver state, compiled code and library handles consume additional memory outside this budget.

[Indexed sampling](randomness.md) reuses validated counter prefixes when the visible axes and origin are unchanged. The CPU prepares the addresses. CUDA generates words and applies the distribution. Automatic sampling considers the first device when the application has configured GPU limits, the law and dtype are eligible, the runtime compiler is available and the request fits device memory. The initial cutoffs are 65,536 entries and 32 admitted units. They are provisional. Tiny requests stay on the CPU under automatic placement. Bitwise policy excludes the GPU normal transform.

Device kernels support signed and unsigned integer components from 8 through 128 bits, including pointer widths, and real and complex `F8E5M2`, `F16`, `BF16`, `F32` and `F64` arithmetic. The three short arithmetic formats emulate each elementary operation and round once to the declared dtype, including each intermediate in complex arithmetic. Norm and normalization require `F32` or `F64` components. Integer arithmetic checks intermediate overflow, division by zero and inexact division before committing. The 128-bit kernels require NVRTC device support for 128-bit integers. The available operations include vector products, matrix products, transpose and adjoint, diagonal, trace, contractions, reductions and floating-point norms, including batched members. Real and complex matrix products, batched matrix products and vector inner products can use cuBLAS. A single matrix with one right-hand column can use its matrix–vector routine. For families with a separate vector per matrix, short rows favor ordered accumulation and longer rows can use strided batched cuBLAS. For real and complex products the runtime also considers a kernel that accumulates terms in index order. It favors this path for small matrices, for tall products with short rows and for a range of double-precision shapes on devices with a high ratio of single-precision to double-precision throughput. For multiple output columns, the ordered matrix kernel uses fused multiply-add. A complex term contributes the real–real product and then the negated imaginary–imaginary product to the real accumulator. The imaginary accumulator receives the real–imaginary product and then the imaginary–real product. On sufficiently wide single-precision products it shares tiles of both inputs across a block. Both schedules preserve the same ordered accumulation. A separate multiplication followed by reduction still rounds at the method boundary. Large F32 and F64 transposes can stage tiles in shared memory to keep neighboring reads and writes together. For these formats negation and conjugation change the sign bit of each affected component, preserving signed zeros and NaN payloads. Each choice honors the current bitwise policy. Repeated contractions can reuse a packed matrix in either axis order. Explicit correspondence maps disable this reuse whenever they change the packed order. A matrix shared by a family of vectors travels to the GPU once. Small real transforms use a dedicated kernel. Larger native floating-point transforms can use one cuBLAS product for the whole family. For real and complex zero-background sparse matrices with native floating-point components and finite vector inputs, ordinary mode uses cuSPARSE. One compressed row representation serves the matrix and its transpose. Ordered products, integer products and short binary formats use row-wise CUDA kernels. The runtime can reserve room for a second orientation at first use when the extra space is at most 64 MiB and fits the device budget. Larger reserves wait for a request for both orientations. The second compressed row representation is built only when needed. Unchanged vectors can stay resident across both products. The check for finite components is cached on complete dense vectors until the next writable access. With less space it can operate on one orientation at a time. For a zero operator and a finite vector, the GPU fills the result directly, including after removal of the last stored entry. Nonfinite vector components require evaluation of the implicit zeros too. The `blas` flag covers dense and sparse library dispatches. Bitwise mode keeps the grouping fixed for each GPU computation. Long native floating-point sums, products and inner products can use a fixed reduction tree. A minimum or maximum carries the winning input position so that ties preserve the earliest component, including its sign on zero. An unordered extremum reports the first comparison that fails. If the first term is a NaN, that comparison happens on the second term. The shape and device memory ceiling determine the tree independently of worker count, completion order or current cache contents. A parallel GPU sum can differ from a sequential CPU sum. For norms and normalization, long members use a fixed partition into blocks. Each block chooses a power of two from the largest component exponent and sums squares relative to that scale. The reciprocal is exact in the component dtype. Combining the scales before taking the square root avoids squaring very large or small input values directly. When extra partials would exceed the numerical device budget, one block can process a whole member. Checked integer accumulation keeps canonical term order. For interleaved axes the runtime prepares two counters that describe the steps and gaps of the retained and reduced indices. The GPU reads the original logical data, and a second pass over partial results uses their compact order. Flat reductions omit the counter calculations. If several groups fail, the reported position is the first failing input in canonical tensor order. The host resolves index identity, packs irregular views and commits successful results. Consecutive operations can reuse unchanged inputs, dense pointwise results and dense contraction results as either operand. Two overlapping contiguous windows of one dense owner can share a single upload for a directly aligned pointwise operation. The two offsets preserve operand order. After a direct assignment of at least 4 KiB, a later window can reuse the assigned interval on the device and upload only its boundaries. This requires an unchanged destination, an exact source interval still on that device and a disjoint workspace region. Otherwise the host supplies the complete window. The upload counter excludes copies within the device. When device space is tight, the planner tries the largest free interval requirements first to keep a resident input usable alongside a scalar. A permutation of the leading member index can run directly on the device, with a host gather when the table would exceed the device budget. Up to six generation and interval records identify reusable device data, including a cached member correspondence. Writes invalidate any overlapping records. The runtime may evict older data, compact the layout or release the entire workspace on growth. A mutable borrow of the host allocation invalidates its cached generation. Outputs return to host memory before the operation completes. Dense pointwise results, contractions, sparse matrix–vector products, family products, cross products, matrix transposes, diagonals, determinants, family norms, normalized outputs, dense conversions, selections and multi-entry reductions of 64 KiB through 16 MiB can use page-locked host memory for direct readback. For a real or complex `F32` or `F64` vector inner product, cuBLAS can write a scalar directly to a mapped host page. The stream completes before Wishbone reads the value. The runtime reuses the allocation and recomputes the scalar on every call. Both kinds of page-locked allocation share a limit of 64 MiB or one eighth of the RAM budget, whichever is smaller. Existing results and snapshots stay live through budget changes. Up to four idle buffers can be reused for the same device and exact byte count. Memory pressure and a lower RAM limit can discard idle buffers. If the optional reservation cannot fit, the same GPU can return the result through ordinary RAM. A fresh result reserves its final allocation once. The adapter checks its byte count against the plan and publishes the initialized elements only after the kernel, arithmetic checks and transfer have succeeded. Use the trace fields `device`, `blas`, `upload_bytes` and `download_bytes` to inspect successful dispatches.

[Local arithmetic](tensors.md#local-arithmetic) uses the CPU under `AUTOMATIC`. Explicit GPU placement evaluates one validated formula per kernel launch. Each completed result is available on the host. The device can reuse the previous input generation across steps. The CUDA evaluator supports up to 16 simultaneously live scalar operands. Deeper expressions report a capacity error before launch. The CPU path has no fixed stack depth. A local update may reuse one unshared CPU vector of the same length and type. Its bytes count toward the memory limit and are released under pressure. Snapshots continue to own their original data.

In ordinary mode, `AUTOMATIC` compares the projected cost of eligible real and complex dense matrix products, large real and complex vector inner products and large contiguous reductions. Real and complex sums, products and norms can return one scalar. Real sums, products, minima and maxima can also reduce selected axes to multiple entries. For one dense result, CUDA can finish the reduction within a warp while retaining the original tree order. Partial reductions also charge for downloading the whole result on every call. On the GPU, reductions over interleaved axes can use one thread per output or a block of threads per output. Ordinary mode accounts for available units, the number of terms per output and the spacing of input reads. Bitwise mode fixes the grouping independently of the unit limit. The estimate accounts for CPU parallelism, device units, workspace capacity, transfer volume and consecutive input reuse. For matrix products it uses the projected throughput and workspace of the selected GPU kernel. Families of aligned dense matrix pairs enter the same comparison. When each matrix is paired with a different vector, `matrix_multiplication` and `matrix_vector_product` share the projection and cached inputs. The runtime estimates this case from input bandwidth and output size. The estimate includes both inputs and every member of the result. The projection for a matrix family credits at most twice the observed number of successive calls. A change in the number of members resets the reuse estimate. Pairing that needs a gather stays on the CPU under automatic selection. A complex term costs four component multiply-adds. Each transfer accounts for both components at the declared precision. The projection charges only for missing operands, including when one vector is already resident. Left and right conjugation count as different operations for consecutive reuse. The ordered kernel needs NVRTC and can run without loading cuBLAS. When statistics are enabled and the same immutable inputs recur, the projection spreads the initial upload over a longer sequence. Changing the operation, an input generation or the dimensions resets this estimate. An immutable input already on the device can be reused by a different reduction without another upload. For a scalar reduction with a small projected gain, the observed sequence must already be long enough to repay one upload at the projected saving per step. A calculation that ends soon after switching to the GPU may finish faster with explicit CPU execution. The current coefficients come from one host and one GPU. Outside the eligible sampling paths, other operations and automatic bitwise calculations run on the CPU. An explicit GPU selection bypasses the cost estimate. A required device operation without a kernel reports `NoKernel`. Determinants of individual and batched square matrices use the same pivot order as the CPU. The device uses a private copy for elimination. Integer elimination checks intermediate products and exact quotients. An empty matrix has determinant one.

Explicit conversion, independent copies, selections, permutations, reshapes, flattening and broadcasts support every encoding, including short binary formats and binary128. For `F8E4M3FN` and `F128`, CUDA also supports negation, conjugation, transpose, adjoint, diagonal extraction and real minima and maxima directly on the encoded components. These dtypes have no general arithmetic kernel. These operations require NVRTC 128-bit integer support. Direct affine views transfer a stride description and irregular selections use logical positions. For narrow views and compressed inputs the host can pack selected values to bound transfers. A whole-owner copy or conversion of uniform and sparse storage processes only stored entries and any background in use. Borrowed views, storage, graph queries and serialization remain host services.

A shared `&Fourier<T>` can serve concurrent transforms. Each CPU call has exclusive scratch during the transform. If the plan's reusable buffer is busy, Wishbone charges a temporary buffer to the active grant and releases it after the call. Independent transforms can share a plan in `parallel::map`.

Explicit GPU execution supports full complex Fourier transforms in F32 and F64 through cuFFT with bitwise mode off. The plan charges workspace against the device allocation. Inverse normalization runs on the host. Real half-spectrum transforms use the CPU. F64 nearest-image pair geometry also supports explicit GPU execution. See the [backend guides](../../../cuda/docs/readme/README.md) for library requirements and device diagnostics.

### Mixing processors in one calculation

The [runnable example](../../../examples/mixed.rs) rotates each vector on an explicitly selected GPU. The next operation requires the CPU. The next calculation starts with the process default. Each method finishes its operation before returning. The GPU result is available in host memory when the CPU starts scaling.

```rust
let rotated = (&vectors)
    .result_in(NEW_OBJ)
    .execute_on(GPU)
    .matrix_vector_product(&rotation, Pairing::ALIGNED)?
    .execute_on(CPU)
    .scalar_multiplication(&half)?
    .finish();
```

An event with a device identifies where the GPU operation ran. Check `upload_bytes` and `download_bytes` on repeated calls. A zero upload can indicate that an unchanged input was already resident. The result still has to reach the host. An individual operation runs on a single processor backend. The runtime can service independent requests concurrently.

### Worker limits and parallel composition

Call `owner.resources().resize(CPU, threads(n))?` in a standalone application or `host.allocation(&task).resize(CPU, threads(n))?` for one grant. The original ceiling stays fixed. A managed increase also needs free host capacity. An invalid or overlapping request returns an error and preserves the previous limit.

A reduction immediately limits admission. The returned `Adjustment` completes after existing jobs release enough workers. Use `is_complete()` to poll or `wait()?` before assigning the released capacity elsewhere. Dropping the handle leaves the change in force. Waiting on an incomplete adjustment from admitted work returns an error to prevent a job from blocking its own release. Read `Runtime::current()?.resources()` for the active limit and ceiling. See [allocation events](../runtime.md#allocation-events) for logging and thresholds.

- A mathematical `.map(...)` builds an expression once. Its receiver, size, placement and available workers determine the execution strategy.
- `parallel::join(left, right)` returns a pair in argument order. `parallel::map(inputs, calculate)` takes independent jobs and returns their results in input order. Each job can run a different sequence of operations. Both inherit the active placement and grant. Nested work shares admitted workers. Excess jobs can run in sequence.
- Ordinary errors allow all jobs to complete. The returned `Error::branches` contains one-based positions and original errors in input order. The group preserves successful edits to separate objects. A caller that needs an all-or-nothing update should prepare independent successors and publish them together. A panic unwinds under Rust's usual rules.

### CPU execution

Wishbone creates its own pool for the process or task grant. Under automatic sizing, a narrower calling Rayon pool also limits the width of that call. All callers share one budget for active numerical workers, even when they call from different Rayon pools. A serial numerical request counts as one worker. A request that cannot reserve a parallel team may continue on the admitted caller.

For short, uniform sweeps over contiguous data, using every worker can cost more than processing the entries. Wide configurations can create a smaller private Rayon pool on first use. All teams reserve their participation from the same budget. In a managed runtime, both inherit the binding of the granting execution scope. The compact team must fit the available stripe slots even when the grant is wider. The caller can process one partition when a permit is available. The bound applies to active numerical work, so the process can have additional sleeping threads. Linux workers in the smaller pool can prefer a faster group of CPUs within their inherited affinity mask. The calling thread keeps its own affinity. If the operating system provides no usable topology information, the workers keep their inherited mask.

`Runtime::cpu_threads()` reports the available pool width. The trace reports participation in an individual request. The CPU limit covers Wishbone numerical work. Other threads in the process can still run.

Dense native `F32` and `F64` arithmetic uses SIMD for complete groups and evaluates remaining entries individually. Complex sums, differences, products and scaling preserve the ordering of the scalar component operations. A fresh product can separate real and imaginary components in SIMD registers. Bitwise mode keeps the group width and the boundary between SIMD and scalar entries independent of worker count. This matters even for NaNs, where different arithmetic paths can retain different payload bits. Complex division uses a scaled scalar algorithm. Independent results can fill their final allocation in parallel, with an exact-size path when a partial vector would exceed the memory budget. Assignments to a private contiguous interval can split across workers after validation.

In ordinary mode, native real and complex matrix products use faer with borrowed ndarray views, including positive-stride views. The runtime passes the admitted Rayon team to the library. A caller that cannot reserve a full team can use its existing worker. Internal library allocations are outside the numerical payload counters.

Applying a common matrix to a family of vectors can use one borrowed transposed matrix view. For real transforms in two, three or four dimensions, Wishbone evaluates short fixed-size loops directly, including when each member has its own matrix. Directly paired real vectors of those lengths use the same short loops for one inner product per member. Cross products compute the three output components together.

For long real and complex norms, faer evaluates fixed blocks of 4,096 real components. Wishbone combines partial norms in order and rescales extreme members when necessary. Each worker can gather a noncontiguous block in logical order. Long native vector inner products use blocks of 4,096 pairs. Each block uses ndarray for real vectors and faer for complex vectors with the requested left or right conjugation. The CPU combines partial results in block order, including when it computes them sequentially under a tight memory budget. A strided operand or explicit pairing can be gathered one block at a time.

For sums along the leading axes, blocks end on complete rows. For one native result, real sums and real or complex products use ndarray within each block. Long complex sums use faer. Both components of each complex product stay together. Native extrema scan SIMD groups and resolve zero ties from the original entries. Block results are combined in logical order. Integer reductions preserve canonical order. A grouped sum or dot product can round differently from a sequential sum. For a different matrix per vector, the CPU can use fixed-size transforms, direct row dot products or faer depending on the row width and bitwise policy.

For families of matrix pairs, small square transforms of size two through four use fixed loops. Larger native pairs can share the worker pool across independent members or use faer within a product. Shared membership axes and reordered members retain their mathematical correspondence. With bitwise reproducibility enabled, matrix products vectorize across independent output columns.

In the operation totals, `parallel` counts Rayon dispatches by request and `simd` counts requests that processed at least one full vector. A trace event reports these paths as flags. Its `workers` field gives the largest number of distinct participating workers in any one dispatch of the request. A parallel request can finish on one worker. The `faer` flag identifies library matrix products, complex sums, complex vector inner products and norms. For a parallel faer call, Wishbone observes the dispatching worker and reports one as a lower bound. The library schedules its internal tasks within the selected pool. The SIMD flag records Wishbone's vector kernel path. The target CPU and compiler determine its machine instructions.

### Waiting for memory

If no compatible plan fits now, the request waits automatically when work already in progress can independently release enough memory. If no compatible plan can fit after those releases or the runtime cannot establish that progress is possible, the call returns `Resources` immediately, before mutation. The caller need not retry temporary shortages. See the [shared memory rules](../runtime.md#temporary-memory-pressure).

## Serialization

The runtime budgets memory and measures [conversion between Rust objects and serialized data](datasets.md). A call reports its own errors directly. A returned snapshot can keep shared buffers alive. The runtime cannot assume that an external component will release them. It has no role in choosing a source or destination, scheduling transfers or reporting their outcomes.

## Statistics

The examples below assume `.log_from(NORMAL)` before the first snapshot. Choose `TRACE` as well for event details.

Use `operations()` for cumulative totals and `events()` for the bounded trace. Select an interval with `since` before requesting a report. Check `dropped()`, `folded()` and `incomplete()` before attributing totals to individual owners.

```rust
use wishbone::runtime::statistics::{Report, ReportFilter, ReportOrder, ReportRows};

let interval = runtime.statistics().since(&start)?;
let divisions = interval.report(
    Report::OPERATIONS,
    &[ReportFilter::Operation("scalar_division")],
    ReportOrder::TOTAL,
)?;
if let ReportRows::Summary(rows) = divisions {
    for row in rows {
        println!("{} calls, {} failures", row.record.calls, row.record.failures);
    }
}
```

An empty filter slice selects every row. Combine `Object`, `Operation` and `DType` to narrow the selection. `Failed` and `Succeeded` require individual outcomes. Aggregation by outcome and sorting by `MAXIMUM` require a complete trace for the interval. An incomplete trace gives `Statistics` for those queries. To inspect retained events, request `Report::EVENTS` with `ReportOrder::COMPLETION`. The result includes the number dropped before filtering and a coverage flag.

The subject table describes the target scope. Currently `LAYOUTS` selects committed changes, `WORKSPACE` selects reservations and memory waits, and `SERIALIZATION` groups serialize, deserialize and verify calls. Packing costs, access-pattern filters, dependencies and separate hashing times remain unmeasured.

| Operation on Statistics | Arguments | Result |
| --- | --- | --- |
| `since` | Earlier cumulative snapshot | Measurements between ordered snapshots of one observation history. Different histories return `Statistics` with reason `Mismatch`. A reversed interval or an interval used as an endpoint returns `Reversed`. |
| `report` | Subject, filters, ordering | Records for the requested measurements |

In standalone mode, runtime snapshots include concurrent work from callers in the process. In managed mode, each grant has its own history. Use `scope.statistics()` at both endpoints. The host history is separate. Within a history, filter by logical object identity to examine one simulation. If two simulations share a tensor and a grant, its records include both.

`Record::gpu` counts requests with a recorded accelerator, including those that subsequently failed. The count is per request, independent of the number of kernels. With failures in a summary row, `gpu.saturating_sub(failures)` gives a lower bound on successful GPU requests. A complete trace can associate each recorded device with its outcome.

Choose a subject from the table below. A filter can restrict the report by logical object identity, operation, access pattern or outcome. Select all entries to inspect the whole process. Order aggregate reports by count, total time, mean time, maximum time or bytes. Events retain execution order.

| Subject | Returned information |
| --- | --- |
| `Report::OPERATIONS` | Counts, elapsed times, time waiting for memory, failures, computation dtype, native or emulated execution and allocations |
| `Report::LAYOUTS` | Initial choice, conversions, triggering requirements, old and new layouts, time, bytes moved and failures |
| `Report::WORKSPACE` | Bytes packed, peak concurrent working memory and measurable packing cost |
| `Report::SERIALIZATION` | Encoding and decoding time, logical and encoded bytes, region reuse, copies, hashing, verification failures, retained and temporary memory and time waiting for memory |
| `Report::EVENTS` | Individual events with timestamps, dependencies, shapes, types and execution details, including a dropped-event count |

Use [the statistics contract](../runtime.md) for counting, timing and scope. Mark gaps in collection explicitly, including intervals when collection was disabled. `Collection::SUMMARY` has no individual event history. Distinguish missing information from a measured zero. The caller can compare snapshots without resetting any other observer's totals.
