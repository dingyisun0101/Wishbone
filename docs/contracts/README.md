# Wishbone contracts

[Project overview](../../README.md) · [User memos](../readme/README.md)

These documents define the planned behavior of Wishbone 0.0.1. Sections marked **Agreed** record decisions. The remaining API proposals are under review. Implementation and benchmarking have yet to begin.

Start with the [public API](api/README.md) for shared rules, including [result destinations](api/README.md#where-a-result-goes) and [failure information](api/README.md#failure-information). The [caller walkthroughs](api/workloads.md) give expected results for the seven release workloads.

| Layer | Caller reference | Behavior |
| --- | --- | --- |
| Scalar | [Values and conversions](api/values.md#scalars) | [Domains, component encodings and arithmetic](scalar.md) |
| Storage | [Standalone storage](api/values.md#standalone-storage) | [Layout, compression and access](storage.md) |
| Tensor | [Indices and tensors](api/tensors.md) | [Index identity](indexing.md) and [tensor arithmetic](tensor-arithmetic.md) |
| Tensor-based concepts | [Vectors, matrices and families](api/objects.md) and [graphs](api/graphs.md) | [Mathematical objects](objects.md) and [graph representations](graphs.md) |

## Shared services

- [Runtime API](api/runtime.md) and [runtime behavior](runtime.md) cover setup, statistics, resource limits and planning.
- [Serialization API](api/datasets.md), [data contract](serialization.md) and [integrity checks](integrity.md) cover conversion between objects and serialized data.
- [Architecture](architecture.md) defines the module boundaries. [Numerical backends](backends.md) defines the requirements on interchangeable implementations.

## Development and verification

The [implementation plan](implementation-plan.md) describes the proposed order of work. The [release criteria](release.md) specify the evidence required for 0.0.1.
