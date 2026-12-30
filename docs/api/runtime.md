# Execution and observation

[Public API](README.md) · Review draft

**Agreed for 0.0.1.** The application explicitly sets up [one runtime per process](../runtime.md#lifetime-and-scope) before any Wishbone work. Libraries and workers then share it automatically. Ordinary calculations execute immediately without a runtime argument.

## Runtime access

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `Runtime::setup` | Initial `RuntimeConfig` | Install the complete process policy once and return a handle to the shared runtime. |
| `Runtime::current()` | — | Return a handle to the existing runtime or report `NotInitialized`. |
| `configure` | Policy settings to change | Apply the requested process-wide settings together or report an error and preserve the previous policy. |
| `io` | — | Access [native I/O](#io-access) on this runtime. |
| `statistics` | — | Return a read-only snapshot of cumulative measurements, effective policy and observation point. |

With default settings, the proposed startup call is `let runtime = Runtime::setup(RuntimeConfig::default())?;`. A library that needs a handle uses `Runtime::current()?`. The application may discard its handle after setup.

Missing setup and duplicate setup are `Configuration` errors with distinct reasons, `NotInitialized` and `AlreadyInitialized`. Invalid initial settings leave the application free to retry. Once setup succeeds, repeating it cannot change policy, clear measurements or disturb pending saves.

Wishbone manages planning, reuse and shutdown. In `Summary` and `Trace` modes the planner may [try an eligible alternative](../runtime.md#bounded-active-exploration) on a recurring request. Each request runs once and returns its own result or error. `Disabled` turns off these trials. No caller action is needed to manage exploration. An unsupported request fails at the affected operation before it changes the target. Earlier successful steps retain their [usual effects](README.md#where-a-result-goes).

### Configuration

Automatic selection and `Summary` collection are the defaults. Configuration covers collection mode (`Disabled`, `Summary` or bounded `Trace`), memory budget and numerical reproducibility.

**Agreed for 0.0.1.** Bitwise reproducibility is opt-in. By default Wishbone optimizes for sustained performance within the requested numerical contract. With [thread-independent bitwise reproducibility](../backends.md#thread-independent-bitwise-reproducibility) enabled, identical logical inputs and operations under the same numerical settings, hardware and software build must produce identical result bits even when the worker count or schedule changes. If the operation cannot meet that policy, it returns `Unsupported` before modifying the destination.

The application supplies its initial policy in `RuntimeConfig`. Later `configure` calls update policy on the same runtime for all callers. A successful change applies to subsequent operations and leaves work already in progress under its original settings. Check any reused execution choice against the current policy. Reading statistics never changes policy.

### Waiting for memory

**Agreed for 0.0.1.** If no compatible plan fits now, the request waits automatically when work already in progress can independently release enough memory. If no compatible plan can fit after those releases or the runtime cannot establish that progress is possible, the call returns `Resources` immediately, before mutation. The caller need not retry temporary shortages. See the [shared memory rules](../runtime.md#temporary-memory-pressure).

## I/O access

Use `runtime.io()` for [native saves, verification and restoration](datasets.md#io-interface). It shares the runtime's memory budget. The application selects `CheckpointMode::Synchronous` (default) or `CheckpointMode::Background` in the runtime configuration. Libraries issue the same save request under either setting.

In background mode, learn separately for each destination and recurring workload. Observe simulation pauses, throughput, time to publication, bytes copied, memory retained and time waiting for earlier writes. Adjust the amount of work in flight, transfer sizes and automatic compression only when observed savings justify the cost. For example, if extra concurrent writes increase the simulation pause without improving completed throughput, reduce concurrency.

Apply the [same memory rules](#waiting-for-memory) to a checkpoint before accepting it. A background submission can pause while earlier writes release capacity. Never skip a requested checkpoint, combine different steps, relax integrity checks or change the selected mode. Honor explicit encoding choices. With collection disabled, use conservative settings without collecting new performance measurements.

### Background errors

The runtime must report a failed [background save](datasets.md#checkpoint-completion) as soon as it knows the outcome, including when the handle has been dropped. Identify the submission, failed operation and cause. Keep this independent of the statistics mode and unrelated numerical calls.

**Agreed for 0.0.1.** If a caller is already waiting, deliver the error directly through `wait`. Otherwise notify the application's error handler once, using the configuration captured at submission. Use standard error by default if no handler is configured. Retain the error for any later `wait` on a live handle. A race between completion, waiting and dropping the handle must never lose the error or count the failure twice.

## Statistics

| Operation on Statistics | Arguments | Result |
| --- | --- | --- |
| `since` | Earlier snapshot | Measurements between observations of the same runtime. Reject reversed intervals or snapshots from different processes. |
| `report` | Subject, filters, ordering | Records for the requested measurements |

Snapshots include concurrent work from every caller in the process. To examine one simulation, filter by its logical object identities and select the relevant interval. If two simulations use the same tensor, its records include both. There is no implicit division into jobs.

Subjects are `Operations`, `Layouts`, `Workspace`, `Serialization` and `Events`. A filter can restrict the report by logical object identity, operation, access pattern or outcome. Select all entries to inspect the whole process. Order aggregate reports by count, total time, mean time, maximum time or bytes. Events retain execution order.

| Subject | Returned information |
| --- | --- |
| Operations | Counts, elapsed times, time waiting for memory, failures, computation dtype, native or emulated execution and allocations |
| Layouts | Initial choice, conversions, triggering requirements, old and new layouts, time, bytes moved and failures |
| Workspace | Bytes packed, peak concurrent working memory and measurable packing cost |
| Serialization | Mode, outcome, logical and transferred bytes, reuse, copies, hashing, verification failures, retained and temporary memory, capacity wait, simulation pause and time to publication |
| Events | Trace entries with timestamps, dependencies, shapes, types and execution details, including a dropped-event count |

Use [the statistics contract](../runtime.md) for counting, timing and scope. Mark gaps in collection explicitly, including intervals when collection was disabled. Summary has no individual event history. Distinguish missing information from a measured zero. The caller can compare snapshots without resetting any other observer's totals.
