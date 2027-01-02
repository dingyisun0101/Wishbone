# Fixed tensor steps on the host’s clock

[Public API](README.md) · [Signatures](../../catalog/realtime.md) · [Runtime](runtime.md)

Use this path when a host application repeatedly evaluates the same local formula and needs control over when each step starts. The host supplies inputs, calls Wishbone synchronously, checks the outcome and decides when to publish outputs. Wishbone starts no timer or background loop. **A successful calculation has no guaranteed completion time.**

Enable the `realtime` Cargo feature on the `wishbone` dependency and import `wishbone::realtime::PrepareRealtime`. The ordinary prelude stays unchanged. The [tested example](../../../src/realtime.rs) updates an interior value from its two neighbors. A host can replace a boundary value before every update.

## Prepare outside the loop

Preparation can allocate and wait for CPU capacity. Start the [shared runtime](runtime.md#when-setup-is-required) and construct a tensor. In a managed process, prepare and run under the same [execution scope](runtime.md). Choose the [destination](../../readme/result-in.md) before calling `prepare_realtime()?`.

| Receiver | State during execution | Result of `finish()` |
| --- | --- | --- |
| `(&source).result_in(NEW_OBJ)` | Independent copy with a fresh identity. Successive steps evolve that copy. | Owned tensor |
| `(&mut field).result_in(SAME_OBJ)` | Exclusive borrow of the original identity. Every successful step commits immediately. | Exclusive borrow of the updated tensor |

Choose one [local operation](tensors.md#local-arithmetic). A `map` uses the current component, a `stencil` uses offsets with one [boundary rule](boundaries.md#discrete-boundaries) per axis, and a `convolution` captures the kernel values and axis correspondence. Preparation evaluates the formula builder once. Changing an external coefficient or kernel later has no effect.

- The tensor keeps its axes, domain and dtype. Real and complex F32 and F64 support addition, subtraction, multiplication, division, additive inversion and conjugation. Other dtypes and scalar functions such as square root return an unsupported-operation error during preparation.
- Automatic and CPU placement select a single CPU caller. Required GPU placement fails explicitly, including in builds with CUDA enabled. A prepared calculation keeps its placement across changes to the default policy.
- Allow space for two dense payloads, the formula instructions and its evaluation stack. An exclusive dense input can supply one payload. Shared or compressed inputs need private dense storage. A retained source or snapshot can keep additional memory live. A failed preparation leaves the receiver intact.

## Run one update

1. Use `write_component(Canonical([…]), value)` to supply a typed value. Positions start at one. A successful write takes effect immediately.
2. Call `execute()` once. All samples see the same input state. Success swaps in the complete output. A failure leaves the exact state at entry, including any preceding writes.
3. Use `read_component(Canonical([…]))` to inspect the current state. Read `statistics()` for saturating counts of completed, busy and failed executions. Component access does not change the counts.

| Failure | Meaning |
| --- | --- |
| `Busy` | CPU admission could not complete immediately. The call returns control without queuing or retrying. |
| `WrongScope` | The active task differs from the grant that prepared this calculation, or no grant is active. |
| `Position` | A read or write supplied an out-of-range canonical position. |
| `Arithmetic` | The first failing output in canonical order, with its coordinate and scalar failure reason. |

A limited worker pool admits at most one prepared step at a time. Existing waiters, competing admission or an exhausted quota can produce `Busy`. Separate grants have separate pools. A step never launches a Rayon team. The calling thread reuses the reserved buffers, performs no heap allocation or deallocation, and skips adaptive planning, general event logging and timing. Step errors carry fixed-size data. Keep formatting, boxing errors, logging, and calls to ordinary tensor APIs outside the loop.

## Time and lifetime

The host owns scheduling, deadlines and the response to missed updates. A late success has already committed. A host that must reject a late value can withhold it from downstream consumers. There is no automatic cancellation or rollback on elapsed time. Platform scheduling, page faults and contention can affect latency. Measure the complete loop on the deployment host.

Call `finish()` or drop the calculation outside the loop to release working memory. Dropping a borrowed calculation leaves the last state in the original tensor. Dropping an owned calculation discards its independent result. A retained plan or payload can keep its task reservation live. Prepare again to change the formula or axes.

The [execution tests](../../../tests/realtime.rs) count allocator calls on the caller thread, compare boundary rules with ordinary Wishbone and check failure recovery. The [managed tests](../../../tests/realtime_managed.rs) check budget failures, scope isolation and reservation lifetimes.
