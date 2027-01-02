# Who owns the runtime?

[Wishbone](../../README.md) · [All memos](README.md)

Start the runtime once in the application when you need managed work. You can prepare scalar values, index sets and axes before that point. Plain scalar arithmetic runs directly on the CPU until setup. Later steps use the configured policy. A library can retrieve the installed runtime with `Runtime::current()?`. A second startup reports `AlreadyInitialized`.

Start the runtime before allocating tensor storage, sampling, serializing or using `execute_on`. When a scheduler owns resource grants, run calculations inside its execution scope. A missing grant is an error, even with logging disabled. See the [setup rules](../contracts/api/runtime.md#when-setup-is-required).

## Share the worker budget

The application receives the sole `RuntimeOwner` at startup. A library gets a read-only view with `Runtime::current()?`. Inspect `.resources().ceiling` and `.resources().limit` even if logging is off.

```mermaid
flowchart TD
    A{"Who starts the work?"}
    A -->|Application| O["start returns the runtime owner"]
    A -->|Task scheduler| H["start_managed returns the host owner"]
    H --> G["Reserve a grant for each task"]
    G --> R["Enter the task with run"]
    O --> W["Calculate under the process budget"]
    R --> T["Calculate under the task budget"]
    T --> V["Runtime::current reads the active limits"]
    W --> V
```

Use an ordinary tensor `.map(...)` for one expression over entries. Use [`parallel::map`](../../README.md#parallel-calculations) when each input starts an independent job. Use `parallel::join` for a pair. Extra jobs wait or run in sequence. Each task may borrow its own mutable state. If a job fails, inspect `error.branches` for all failures in input order. Other successful jobs keep their changes.

An application can lower its limit with `owner.resources().resize(CPU, threads(2))?.wait()?`. A scheduler uses `host.allocation(&task)` in place of `owner.resources()`. The owner can raise the limit again up to the original ceiling if sufficient capacity remains. A smaller budget applies to new work immediately. Wait for existing work to drain before giving those workers to another task.

Use `.collect(TRACE).log_from(IMPORTANT)` to inspect changes with `statistics().allocation_events()`. Successful changes use `IMPORTANT`, refusals use `CRITICAL`, and ordinary participation uses `NORMAL`. `statistics().allocations()` counts changes and refusals separately from mathematical operations. The default threshold records refusals.

```mermaid
sequenceDiagram
    participant Owner
    participant Runtime
    participant Work as Existing jobs
    Owner->>Runtime: Reduce the limit from eight to four workers
    Runtime-->>Owner: Return an adjustment handle
    Note over Runtime,Work: Six workers remain active. New admissions wait.
    Work-->>Runtime: Two workers finish
    Runtime->>Runtime: Record completion if logging permits
    Runtime-->>Owner: wait returns and four slots can be reassigned
```

## Measure a task inside a long-lived worker

The scheduler decides which tasks may start. Start one managed runtime in the worker, then give each task its own grant. The model uses the same Wishbone operations inside `run` as it would in a standalone process. A scheduler can pass its reservation token as the second argument to `grant`. This example uses `()` because the worker owns its entire budget.

```rust
use wishbone::{prelude::*, runtime::*, Result};

fn main() -> Result<()> {
    let policy = Runtime::DEFAULT.limit(CPU, threads(1)).limit(RAM, mib(8));
    let host = policy.start_managed()?;
    for (value, expected) in [(2.0_f64, 4.0), (3.0, 9.0)] {
        let task = host.grant(policy.log_from(NORMAL), ())?;
        let start = task.statistics();
        let x = scalar!(Real, F64, value);
        let square = task.run(|| {
            Ok((&x).result_in(NEW_OBJ).scalar_multiplication(&x)?.finish())
        })?;
        let interval = task.statistics().since(&start)?;
        assert!(!interval.incomplete());
        assert_eq!(interval.operations().map(|(_, _, _, row)| row.calls).sum::<u64>(), 1);
        assert_eq!(square.native(), expected);
    }
    Ok(())
}
```

Take both snapshots from the same grant. Keeping a statistics snapshot for later analysis is safe. Retaining a tensor, view or serialized buffer can keep the grant's resources reserved after `run` returns. Drop the last such owner before scheduling a task that needs that capacity.

For mixed execution, check [which operations ran](performance.md#verify-mixed-execution) before accepting a result. Admission alone tells you which devices the task may use.

## When the application supplies the clock

Use [real-time mode](../../README.md#real-time-mode) when the same calculation runs on each incoming sample. Enable the `realtime` Cargo feature and import `wishbone::realtime::PrepareRealtime`. The [live signal filter](../../README.md#smooth-a-live-signal) prepares a stencil once and carries its output from one reading to the next.

**Before the first sample**, start the shared runtime and prepare the calculation. Budget for two dense tensor payloads plus the formula and its evaluation stack. An exclusively owned dense tensor can supply one payload with `SAME_OBJ`. With `NEW_OBJ`, the source stays available and the independent copy evolves on each step. Preparation captures constants and convolution weights. Prepare again if they change.

**For each sample**, use `write_component` to supply the input at a one-based `Canonical` position. Call `execute()` and check the result before reading the output. In a managed application, use the same execution scope for preparation, component access and execution.

| Outcome | What the application can do |
| --- | --- |
| `Ok(())` | Read the updated state. If the result arrived late, the application can withhold it from consumers. The state has already advanced. |
| `StepError::Busy` | Retry or skip the update. Any input written before the call is still present. |
| `StepError::Arithmetic` | Inspect the reason and output coordinate. Correct the input before retrying. No partial output was committed. |
| `StepError::Position` or `StepError::WrongScope` | Check the component coordinates or return to the grant that prepared the calculation. |

**For [prepared CUDA steps](cuda/realtime.md)**, `execute()` waits for the worker. Use `submit()` to return immediately, then call `try_complete()` once per host update. While it returns `Pending`, keep the previous sample available to consumers. Wait for `Complete` before reading from the calculation or writing the next sample. A second submission returns `Busy` and leaves the first one outstanding.

**Outside the loop**, use `statistics()` for the completed, busy and failed step counts. Prepared steps skip ordinary runtime tracing. Measure elapsed time in the application, including input and output handling. Call `finish()` outside the time-sensitive interval to release the working memory. See the [execution contract](../contracts/api/realtime.md) for admission rules and the [API catalog](../catalog/realtime.md) for exact signatures.

## Observe one interval

Default logging collects critical events only. For a short investigation, enable `NORMAL` before taking the first statistics snapshot. This example updates the third component of a vector and inspects the interval containing the update.

```rust
use wishbone::{prelude::*, runtime::*, Result};

fn main() -> Result<()> {
    let runtime = Runtime::DEFAULT.log_from(NORMAL).collect(TRACE).start()?;
    let mut v = Vector::<Real, F64>::new(Axis::new(3, None), Fill(scalar!(Real, F64, 0.)))?;
    let start = runtime.statistics();
    v.write_component(Flat(3), scalar!(Real, F64, 4.))?;
    let interval = runtime.statistics().since(&start)?;
    for (_, operation, dtype, record) in interval.operations() {
        println!("{operation} on {dtype} used {} layout changes", record.layout_changes);
    }
    Ok(())
}
```

`SUMMARY` aggregates operations. `TRACE` also retains a bounded event history. Use `IMPORTANT` to diagnose changes in layout, memory waits, trials and emulation. Lowering the threshold later cannot reconstruct events that were filtered out. Compare times under the logging policy used in production.

## Set the budget at the boundary

A CPU limit sets a ceiling. For a short sweep over a contiguous tensor, Wishbone can use a smaller team so the caller spends less time waiting for workers. In a managed application the smaller team uses the same grant. `cpu_threads()` reports the available width. The trace shows how many workers actually participated.

Repeated matrix products can reuse result memory after the previous result and its last view are gone. Keeping two successive results for comparison is safe. Wishbone reserves separate storage for live results. Size the budget for all the outputs you keep.

Use `limit(CPU, threads(4))` to cap workers and `limit(RAM, gib(2))` for numerical memory. Leave headroom for application allocations, external libraries and the rest of the process. A numerical budget alone cannot enforce a whole-process memory ceiling.

For an NVIDIA device, set the device count, permitted streaming multiprocessors and numerical memory per device separately. The [placement example](cuda/setup.md#verify-placement) sets all three. Check [memory and transfers](cuda/memory.md) when a workload reuses inputs.

A scheduler can instead call `start_managed` once and grant a scope to each task. Enter the scope on a worker before calling numerical methods. A retained numerical owner can keep its grant alive after a task returns. Check outstanding owners before retrying a denied grant.

[Runtime setup](../contracts/api/runtime.md) · [Managed workloads](../contracts/immediate.md#hosts) · [Measuring a workload](performance.md)
