# Wishbone specification

[Project overview](../../README.md) · [User memos](../readme/README.md) · [Documentation and Mermaid conventions](../README.md#drawing-and-maintaining-figures)

The public API review is complete for all four layers. This specification defines the target behavior for the first working release. The [current implementation](implementation-plan.md#implementation-status) covers part of the specification. Existing [measurements](../../README.md#performance-measurements) cover specific builds and workloads. The [0.0.1 candidate](../measurements/882c1a0/README.md) passed verification and all 21 sustained workload comparisons. [Packaging](release.md#packaging) was completed for 0.0.1. The [immediate execution extension](immediate.md) covers 0.0.2. The [current workspace](release.md#packaging-the-current-workspace) provides Wishbone and Wishbone Physics. Both expose [CUDA acceleration](../readme/cuda/README.md) through a feature.

The [immediate execution and physics guide](immediate.md) maps prior scientific capabilities to the current workspace. See the [release record](../measurements/0d74ea6/README.md) for measured coverage.

## Public layers

Each layer works without the layers above it. The [public API reference](api/README.md) defines how callers express operations. The [import contract](api/imports.md) defines what comes from the prelude, optional subjects and explicit imports. The linked contracts define the results and errors that every implementation must produce.

| Layer | Caller reference | Required behavior |
| --- | --- | --- |
| 0 · Scalar | [Values and conversions](api/values.md#scalars) | Keep mathematical domain and component dtype [independent](scalar.md). Ordinary arithmetic preserves both. Only explicit conversion changes dtype. |
| 1 · Storage | [Standalone storage](api/values.md#standalone-storage) | Provide logical access to wrapped values. Preserve their bits through [automatic layout changes and compression](storage.md). |
| 2 · Tensor | [Indices and tensors](api/tensors.md) | Keep order and extents fixed. Use [index identity](indexing.md) to align labelled entries and [free indices](tensor-arithmetic.md) to determine result axes. |
| 3 · Tensor-based concepts | [Vectors, matrices and families](api/objects.md) and [graphs](api/graphs.md) | Respect [axis roles, matrix declarations and family membership](objects.md). Preserve [graph identities and connectivity](graphs.md) unless the caller explicitly permits a lossy projection. |

## Rules across layers

- Set up the [shared runtime](api/runtime.md#runtime-access) once before the application requests managed execution. The caller specifies mathematical intent. Wishbone selects the physical layout and execution path.
- Use [wrapped numerical values](api/README.md#domain-and-dtype) and explicit mathematical methods. Infer a type only when the local inputs or expected result determine it unambiguously.
- Choose [`NEW_OBJ` or `SAME_OBJ`](api/README.md#where-a-result-goes) once per calculation. Construction, observations, borrowing, direct edits and serialization have their own calls.
- Each step [reports its own failure](api/README.md#failure-information) and leaves the last successful state intact. A caller never needs to read statistics to discover an error.

## Shared services

- [Runtime API](api/runtime.md) and [runtime behavior](runtime.md) cover setup, statistics, resource limits and planning.
- [Serialization API](api/datasets.md), [data contract](serialization.md) and [integrity checks](integrity.md) cover conversion between objects and serialized data.
- [Architecture](architecture.md) defines the module boundaries. The [backend contract](backends.md) defines the requirements for interchangeable implementations.

## Development and verification

Follow the [implementation phases](implementation-plan.md) from arithmetic regressions through seven [caller walkthroughs](api/workloads.md). The [two-particle update](implementation-plan.md#first-working-calculation) remains a regression fixture. The [benchmark phases](benchmark-plan.md) specify how to collect the evidence required by the [release criteria](release.md).

After the 0.0.1 implementation round, [I6–I8](implementation-plan.md#replacing-physics-in-parallel) address the [24 reviewed capabilities](pip-coverage.md) needed to replace Physics-in-Parallel. The [scalar limits](api/scalar-functions.md#accuracy-of-transcendental-functions), [reference values](scalar-accuracy.md#reference-vectors), [sampling API](api/randomness.md), [replay contract](randomness.md) and [qualification checks](randomness-checks.md) apply to that stage.
