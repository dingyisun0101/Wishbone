# Execution and observation

[Public API](README.md) · Review draft

**Agreed for 0.0.1.** Wishbone starts [one runtime per process](../runtime.md#lifetime-and-scope) on first use. Ordinary calls execute immediately. Applications, libraries and workers share the runtime automatically. A simulation can run from start to finish without calling any runtime method.

## Runtime access

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `Runtime::current()` | — | Access the shared runtime. Calling this first initializes the same runtime used by subsequent calculations. |
| `configure` | Policy settings to change | Apply the requested process-wide settings together or report an error and preserve the previous policy. |
| `statistics` | — | Return a read-only snapshot of cumulative measurements, effective policy and observation point. |

These are the only public runtime operations. Wishbone manages initialization, planning, reuse and shutdown. The caller writes the calculation once. Observing a call never executes it again. An unsupported request fails at the affected operation before it changes the target. Earlier successful steps retain their [usual effects](README.md#where-a-result-goes).

### Configuration

Automatic selection and `Summary` collection are the defaults. Proposed settings cover collection mode (`Disabled`, `Summary` or bounded `Trace`), memory budget and numerical reproducibility requirements. The application can require bitwise reproducibility for a stated execution configuration. If an operation cannot meet the requirement, return `Unsupported` without weakening it.

Configuration affects all callers in the process. Applications should set policy centrally. A successful change applies to subsequent operations and leaves work already in progress under its original settings. Check any reused execution choice against the current policy. Reading statistics never changes policy.

## Statistics

| Operation on Statistics | Arguments | Result |
| --- | --- | --- |
| `since` | Earlier snapshot | Measurements between observations of the same runtime. Reject reversed intervals or snapshots from different processes. |
| `report` | Subject, filters, ordering | Records for the requested measurements |

Snapshots include concurrent work from every caller in the process. To examine one simulation, filter by its logical object identities and select the relevant interval. If two simulations use the same tensor, its records include both. There is no implicit division into jobs.

Subjects are `Operations`, `Layouts`, `Workspace`, `Serialization` and `Events`. A filter can restrict the report by logical object identity, operation, access pattern or outcome. Select all entries to inspect the whole process. Order aggregate reports by count, total time, mean time, maximum time or bytes. Events retain execution order.

| Subject | Returned information |
| --- | --- |
| Operations | Counts, elapsed times, failures, computation dtype, native or emulated execution and allocations |
| Layouts | Initial choice, conversions, triggering requirements, old and new layouts, time, bytes moved and failures |
| Workspace | Bytes packed, peak concurrent working memory and measurable packing cost |
| Serialization | Logical, reused, transferred, copied and hashed bytes, verification failures, temporary memory, checkpoint pause and completion times |
| Events | Trace entries with timestamps, dependencies, shapes, types and execution details, including a dropped-event count |

Use [the statistics contract](../runtime.md) for counting, timing and scope. Mark gaps in collection explicitly, including intervals when collection was disabled. Summary has no individual event history. Distinguish missing information from a measured zero. The caller can compare snapshots without resetting any other observer's totals.
