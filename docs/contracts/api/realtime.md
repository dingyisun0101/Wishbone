# Fixed tensor steps on the host’s clock

[Public API](README.md) · [Signatures](../../catalog/realtime.md) · [Runtime](runtime.md)

Use this path when a host application repeatedly evaluates the same local formula and needs control over when each step starts. The host supplies inputs, starts each update, checks the outcome and decides when to use outputs. A CUDA worker runs only in response to a submission. Wishbone starts no timer. **A successful calculation has no guaranteed completion time.**

Enable the `realtime` Cargo feature on the `wishbone` dependency and import `wishbone::realtime::PrepareRealtime`. The ordinary prelude stays unchanged. The [tested example](../../../src/realtime.rs) updates an interior value from its two neighbors. A host can replace a boundary value before every update.

## Prepare outside the loop

Preparation can allocate and wait for CPU capacity. Start the [shared runtime](runtime.md#when-setup-is-required) and construct a tensor. In a managed process, prepare and run under the same [execution scope](runtime.md). Choose the [destination](../../readme/result-in.md) before calling `prepare_realtime()?`.

| Receiver | State during execution | Result of `finish()` |
| --- | --- | --- |
| `(&source).result_in(NEW_OBJ)` | Independent copy with a fresh identity. Successive steps evolve that copy. | Owned tensor |
| `(&mut field).result_in(SAME_OBJ)` | Exclusive borrow of the original identity. By default, each successfully collected step commits immediately. Selective observation defers publication until `finish()?`. | Exclusive borrow of the updated tensor |

Choose one [local operation](tensors.md#local-arithmetic). A `map` uses the current component, a `stencil` uses offsets with one [boundary rule](boundaries.md#discrete-boundaries) per axis, and a `convolution` captures the kernel values and axis correspondence. Preparation evaluates the formula builder once. Changing an external coefficient or kernel later has no effect.

- The tensor keeps its axes, domain and dtype. Real and complex F32 and F64 support addition, subtraction, multiplication, division, additive inversion and conjugation. Other dtypes and scalar functions such as square root return an unsupported-operation error during preparation.
- Automatic and CPU placement select a single CPU caller. For [CUDA execution](../../readme/cuda/realtime.md), enable both `cuda` and `realtime` and require `GPU` or `Execution::device(handle)` before preparation. An unavailable or unsupported placement returns an error. A prepared calculation keeps its placement across changes to the default policy.
- Allow space for two dense payloads, the formula instructions and its evaluation stack. An exclusive dense input can supply one payload. Shared or compressed inputs need private dense storage. A retained source or snapshot can keep additional memory live. A failed preparation leaves the receiver intact.
- CUDA requires a nonempty tensor with at most `i32::MAX` components and a formula stack depth of at most 16. Preparation loads and warms the formula on a private stream without advancing the state. It reserves two device payloads plus instructions, alignment and status within the device budget. Host storage also includes one dirty byte per component and an offset per selected observation. Runtime budgets cover numerical storage. Allow extra memory for driver resources and the worker thread.

## Run one update

1. Use `write_component(Canonical([…]), value)` to supply a typed value. Positions start at one. A successful write takes effect immediately.
2. Call `execute()` once. All samples see the same input state. Success swaps in the complete output. A failure leaves the exact state at entry, including any preceding writes.
3. Use `read_component(Canonical([…]))` to inspect the current state. Read `statistics()` for saturating counts of completed, busy and failed executions. Component access does not change the counts.

| Failure | Meaning |
| --- | --- |
| `Busy` | The plan is occupied or CPU admission failed. A declined submission leaves any existing step outstanding. A busy result from `try_complete()` ends the request without advancing. |
| `NoSubmission` | There is no outstanding GPU submission to collect. |
| `RequiresGpu` | A CPU calculation received a GPU submission or completion call. |
| `Unobserved` | The position is valid but outside the selected readback set. |
| `Device` | The CUDA worker or driver failed. Retire this calculation. |
| `WrongScope` | The active task differs from the grant that prepared this calculation, or no grant is active. |
| `Position` | A read or write supplied an out-of-range canonical position. |
| `Arithmetic` | The first failing output in canonical order, with its coordinate and scalar failure reason. |

A limited worker pool admits at most one prepared step at a time. Existing waiters, competing admission or an exhausted quota can produce `Busy`. Separate grants have separate pools. A step never launches a Rayon team. The caller reuses the reserved buffers and skips adaptive planning, general event logging and timing. The caller-side tests check for zero Rust heap allocations and deallocations. This check excludes the driver and the CUDA worker. Step errors carry fixed-size data. Keep formatting, boxing errors, logging, and calls to ordinary tensor APIs outside the loop.

## Submit and collect a GPU step

`execute()` waits for the worker. Alternatively, `submit()` hands off one step without waiting for device work. Check `try_complete()` once at a time. `Pending` means the request is outstanding. `Complete` publishes the output and consumes the request. The two calls use a nonblocking check of the worker state and make no CUDA calls on the caller. During an outstanding request, another submission or access to a valid component returns `Busy`. A poll outside the original grant reports `WrongScope` and preserves the request. Polling `Pending` or `NoSubmission` does not increment the execution counters.

The worker uploads changed inputs and reuses the device state. It checks arithmetic status before transferring output. Ordinary work and prepared workers take turns binding the same CUDA context in request order. An operation already in progress can delay a step. Device execution remains subject to the original grant and memory limits.

By default each completed step returns the entire field. For selective readback consume an idle GPU calculation with `observe_components([…])?`. The positions must be distinct and in range. An empty array requests status alone. `Observed` accepts writes at every valid position but reads only selected positions. Its successful steps advance device state. The borrowed tensor stays at its pre-observation state until `Observed::finish()?` waits for any outstanding step and downloads the full state, including later writes. Dropping the session or failing to finish discards its unpublished work.

## Time and lifetime

The host owns scheduling, deadlines and the response to missed updates. A late success has already committed. A host that must reject a late value can withhold it from downstream consumers. There is no automatic cancellation or rollback on elapsed time. Platform scheduling, page faults and contention can affect latency. Measure the complete loop on the deployment host.

Finish or drop outside the loop. Worker teardown can wait. For full readback, collect the final step before `Prepared::finish()`. Finishing or dropping this way discards any uncollected output. Dropping a borrowed calculation leaves the last published state in the original tensor. Dropping an owned calculation discards its independent result. A retained plan or payload can keep its task reservation live. Prepare again to change the formula or axes.

The [execution tests](../../../tests/realtime.rs) count allocator calls on the caller thread, compare boundary rules with ordinary Wishbone and check failure recovery. The [managed tests](../../../tests/realtime_managed.rs) check budget failures, scope isolation and reservation lifetimes. The hardware tests cover [submission and readback](../../../tests/realtime_cuda.rs) and [managed CUDA grants](../../../tests/realtime_cuda_managed.rs).
