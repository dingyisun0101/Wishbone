# Wishbone 0.0.1 specification

[Project overview](../../README.md) · [User memos](../readme/README.md)

The public API review is complete for all four layers. This specification defines the target behavior for the first working release. The [current implementation](implementation-plan.md#implementation-status) covers part of the specification. Existing [measurements](../../README.md#performance-measurements) cover specific builds and workloads. Full release qualification remains open.

## Public layers

Each layer works without the layers above it. The [public API reference](api/README.md) defines how callers express operations. The [import contract](api/imports.md) defines what comes from the prelude, optional subjects and explicit imports. The linked contracts define the results and errors that every implementation must produce.

| Layer | Caller reference | Required behavior |
| --- | --- | --- |
| 0 · Scalar | [Values and conversions](api/values.md#scalars) | Keep mathematical domain and component dtype [independent](scalar.md). Ordinary arithmetic preserves both. Only explicit conversion changes dtype. |
| 1 · Storage | [Standalone storage](api/values.md#standalone-storage) | Provide logical access to wrapped values. Preserve their bits through [automatic layout changes and compression](storage.md). |
| 2 · Tensor | [Indices and tensors](api/tensors.md) | Keep order and extents fixed. Use [index identity](indexing.md) to align labelled entries and [free indices](tensor-arithmetic.md) to determine result axes. |
| 3 · Tensor-based concepts | [Vectors, matrices and families](api/objects.md) and [graphs](api/graphs.md) | Respect [axis roles, matrix declarations and family membership](objects.md). Preserve [graph identities and connectivity](graphs.md) unless the caller explicitly permits a lossy projection. |

## Rules across layers

- Set up the [shared runtime](api/runtime.md#runtime-access) once at application startup. The caller specifies mathematical intent. Wishbone selects the physical layout and execution path.
- Use [wrapped numerical values](api/README.md#domain-and-dtype) and explicit mathematical methods. Infer a type only when the local inputs or expected result determine it unambiguously.
- Choose [`NEW_OBJ` or `SAME_OBJ`](api/README.md#where-a-result-goes) once per calculation. Construction, observations, borrowing, direct edits and serialization have their own calls.
- Each step [reports its own failure](api/README.md#failure-information) and leaves the last successful state intact. A caller never needs to read statistics to discover an error.

## Shared services

- [Runtime API](api/runtime.md) and [runtime behavior](runtime.md) cover setup, statistics, resource limits and planning.
- [Serialization API](api/datasets.md), [data contract](serialization.md) and [integrity checks](integrity.md) cover conversion between objects and serialized data.
- [Architecture](architecture.md) defines the module boundaries. The [backend contract](backends.md) defines the requirements for interchangeable implementations.

## Development and verification

The [implementation plan](implementation-plan.md) starts with a [two-particle update](implementation-plan.md#first-working-calculation). The [caller walkthroughs](api/workloads.md) give expected results for seven scientific workloads. The [release criteria](release.md) define the correctness, memory and sustained performance evidence required for 0.0.1.

The [next stage](implementation-plan.md#replacing-physics-in-parallel) begins immediately after this implementation round and targets full replacement of Physics-in-Parallel. The [coverage inventory](pip-coverage.md) records all 24 reviewed capabilities. The first implementation task is to correct [division by zero](pip-coverage.md#cpu-checks-after-the-api-review). The [scalar function limits](api/scalar-functions.md#accuracy-of-transcendental-functions) and [reference values](scalar-accuracy.md#reference-vectors) cover accuracy. The [sampling API](api/randomness.md), [replay contract](randomness.md) and [qualification plan](randomness-checks.md) specify the randomness work for that stage. Implementation and qualification remain open.
