# Execution and observation

[Public API](README.md) · Review draft

Ordinary calls run immediately in the current execution context. The default context uses `Summary` collection and automatic selection. An application may create a separate context for a simulation or prepare the known work before executing it. The same numerical methods apply in each case.

## Capabilities and execution

| Owner | Operation | Arguments | Result and effect |
| --- | --- | --- | --- |
| Runtime | `current` | — | Handle to the active context, including the default when no context was selected |
| Runtime | `new` | Collection mode, memory budget | Independent context. Use `Disabled`, `Summary` or `Trace` with an event limit. A budget is a byte limit or the system default. |
| Runtime | `run` | Caller-supplied calculation | Run the calculation in this context and return its result. Restore the preceding context when the call ends. |
| Runtime | `support` | Operation and argument descriptions | Capability report for the specified types and requirements |
| Runtime | `prepare` | Workload | Checked `Plan` for this context. Report unsupported operations or incompatible requirements before execution. |
| Plan | `describe` | — | Ordered operation descriptions, applicable bindings, computation dtypes, emulation, storage requirements and estimated costs where available |
| Plan | `run` | Caller-supplied calculation | Execute ordinary calls under the prepared context and return the calculation's result |

The capability report distinguishes storage support from arithmetic. For computation it gives `Native`, `Emulated` or `Unsupported` for each applicable backend, with the reason for any restriction. It reports the selected computation dtype. A caller can check for software emulation without running the calculation.

A workload is an ordered list of operation descriptions. Each specifies the method, object identities and operand roles, axis arguments, access and result requirements, and expected repetition count when known. Value types and shapes come from the operands. The caller can request bitwise reproducibility for a stated execution configuration. Report an unsupported request before starting that work. An estimate may be unavailable. It is never a measurement.

The plan retains the descriptions needed for execution. Preparation leaves the caller free to edit the values. Running a plan executes the supplied calculation once. Repetition counts inform selection and never cause extra applications of an operation. A newly encountered request follows the same [automatic adaptation rules](../storage.md#adapting-to-requests) as a standalone call. A compatible physical storage replacement does not require the caller to prepare again.

## Statistics

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| Runtime | `statistics` | — | Snapshot of cumulative statistics with a context identity and observation point |
| Statistics | `since` | Earlier snapshot | Statistics for the intervening interval from that context. Reject an unrelated context or reversed interval. |
| Statistics | `report` | Subject, filters, ordering | Records for the requested measurements |

Subjects are `Operations`, `Layouts`, `Workspace`, `Serialization` and `Events`. A filter can restrict the report by logical object identity, operation, access pattern or outcome. Select all entries explicitly to inspect a whole run. Order aggregate reports by count, total time, mean time, maximum time or bytes. Events retain execution order.

| Subject | Returned information |
| --- | --- |
| Operations | Counts, elapsed times, failures, dtype, emulation and allocations |
| Layouts | Initial choice, conversions, triggering requirements, old and new layouts, time, bytes moved and failures |
| Workspace | Bytes packed, peak concurrent working memory and measurable packing cost |
| Serialization | Logical, reused, transferred, copied and hashed bytes, verification failures, temporary memory, checkpoint pause and completion times |
| Events | Trace entries with timestamps, dependencies, shapes, types and execution details, including a dropped-event count |

Use [the statistics contract](../runtime.md) for counting, timing and scope. Disabled collection reports unavailable measurements. Summary has no individual event history. Report missing information distinctly from a measured zero. The caller can compare snapshots without resetting any other observer's totals.
