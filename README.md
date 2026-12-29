# Wishbone

Wishbone is a Rust project for storing and operating on typed numerical data, including tensors and graphs. It is designed for independent use and as the numerical backend for NSwan.

**Status** — Design and contract review. Implementation has not started.

> [!IMPORTANT]
> **Wishbone selects [software emulation](#automatic-software-emulation) automatically** when native arithmetic is unavailable and a compatible software implementation exists. Emulation preserves the requested precision, but it can increase the cost of **every simulation step**. Check the execution plan before a long run.

## Mathematical domains and machine types

The mathematical domain and the machine dtype are independent choices. NSwan or another caller defines the mathematical meaning of a value. Wishbone handles its concrete representation. A machine dtype specifies how a component is represented.

## Component dtypes

Wishbone's planned scalar layer covers unsigned integers (`u`), signed integers (`i`) and floating-point components (`f`). The numeric suffix gives the bit width of **one component**.

| Bits per component | Unsigned | Signed | Floating point |
| --- | --- | --- | --- |
| 8 | `u8` | `i8` | `f8` with an explicit format, such as E4M3FN or E5M2 |
| 16 | `u16` | `i16` | `f16` (binary16), `bf16` (bfloat16) |
| 32 | `u32` | `i32` | `f32` (binary32) |
| 64 | `u64` | `i64` | `f64` (binary64) |
| 128 | `u128` | `i128` | `f128` (binary128) |
| Pointer width | `usize` | `isize` | — |

The table defines the design scope. [Rust's native numeric types](https://doc.rust-lang.org/reference/types/numeric.html) cover only part of it. Each backend must report which operations it supports for each dtype. Conversions require explicit selection.

Serialization records the component family, actual bit width and exact encoding. This distinguishes [8-bit floating-point formats](https://onnx.ai/onnx/technical/float8.html) and preserves the original width of pointer-sized integers across machines.

## Automatic software emulation

Wishbone selects an implementation for each operation at the requested computation dtype. The caller does not need to enable emulation. Storage support alone does not guarantee arithmetic support.

| Available implementation | Wishbone behavior |
| --- | --- |
| Native arithmetic meets the requested numerical contract | Use native arithmetic. |
| Only software emulation meets the contract | Use software emulation automatically. |
| Neither meets the contract | Report the unsupported operation and dtype. Never silently change precision. |

For example, a machine may store `f128` values but lack native `f128` multiplication. Wishbone uses a compatible software multiplier if available. Substituting `f64` multiplication and widening the result would violate this contract.

For prepared workloads, the execution plan must identify each emulated operation and its computation dtype before the run starts. When comparing backends, measure one-time preparation separately from sustained throughput with emulation active.

## Logical values and layout

The caller chooses how components form a logical value.

| Example | Component dtype | Components per value |
| --- | --- | --- |
| Population count | `u64` | One |
| Signed displacement in lattice sites | `i32` | One |
| Real amplitude | `f32` | One |
| Complex amplitude in Cartesian form | `f32` | Two |

An array of 100 complex values still has 100 logical elements. Storage can interleave the components or group them by component. A layout change must preserve the logical shape, component dtype and values.

## Indexing

Wishbone follows mathematical and physical conventions in its public notation and operations. Where conventions differ, state the choice explicitly. A declared index set takes precedence. Ordinary matrix entries use $A_{ij}$ with $1 \le i \le m$ and $1 \le j \le n$. A spacetime index can range over $0,1,2,3$. Storage offsets are internal to the backend.

An **Index** identifies a member of a mathematical index set. It can exist before any tensor does. An **Indexer** maps that identity to a logical position in a tensor. For example, the same particle can occupy different rows in position and velocity tensors.

Canonical coordinates, flat positions and custom indices can coexist on one tensor. See [Indices and indexers](docs/indexing.md) for the addressing conventions and [Selection and reshaping](docs/indexing.md#selection-and-reshaping) for how indices carry through structural operations.

## Tensor arithmetic

[Tensor operations](docs/tensor-arithmetic.md) align entries by index identity. The caller specifies which indices to contract or broadcast. This lets a mass tensor and a velocity tensor refer to the same particles in different orders without changing the physical meaning of the calculation.

## Graphs

Graphs are a planned tensor-based concept alongside vectors and matrices. The scope includes **bidirectional conversion between vertex and edge records and matrix or tensor representations**. An incidence representation can preserve individual edges, even when several edges join the same vertices. A caller can also request an aggregate such as a weighted adjacency matrix.

See [Graph representations and conversion](docs/graphs.md) for the distinction between reversible conversions and projections, including how to represent hyperedges, loops and isolated vertices.

## Automatic layout changes

**Wishbone chooses one layout for all operations on a tensor in a workload.** Once it has selected a layout for A and B together, alternating A and B must cause zero further layout changes, regardless of the tensor's initial layout.

For a prepared run, consider all known operations during preparation. For a standalone tensor, retain the access requirements discovered so far. When a new request requires a different layout, satisfy it automatically as part of that request while preserving support for previous operations. The caller does not have to convert storage, repeat preparation or retry the request.

Choose the layout and compatible kernels with the best projected sustained performance across the workload, subject to the memory budget and numerical contract. A kernel's preferred traversal order is a performance consideration. For example, a particle update can access rows and a coordinate reduction can access columns of the same buffer using strides. Neither operation needs a separate full copy.

An explicit request for a particular physical memory order is stronger. In a matrix with at least two rows and two columns, giving both axes a stride of one element would place entries $A_{12}$ and $A_{21}$ at the same address. If callers require incompatible physical layouts simultaneously, report the conflict and preserve the tensor.

For example, a tensor of one million identical masses can start by storing a single value. As the workload becomes known, consider these requests in order.

| Request | Storage behavior |
| --- | --- |
| Read a mass or fill the entire tensor with a new constant | Keep uniform storage. |
| Change one mass to a different value | Choose storage that supports the edit and all other known requests, then apply the edit. |
| Request a contiguous, writable slice of all masses | Materialize a contiguous buffer before returning the slice if the current layout cannot provide one. |

Wishbone refreshes any affected internal bindings without invalidating live borrows. A layout change must be lossless and must never introduce an implicit dtype conversion. If conversion fails, including when no compatible layout fits the available resources, Wishbone reports the failure and leaves the original tensor intact.

The request that triggers a layout change may pay for allocation and data movement. Include these costs in execution measurements whenever they occur, and report steady-state throughput separately.

## Runtime statistics

Wishbone will include a small runtime across all four layers. Its default **Summary** mode lets downstream applications identify which operations trigger layout changes, how often they occur and how much time they take. Applications can query statistics for a run or compare snapshots over a specific interval.

See [Runtime statistics and layout diagnostics](docs/runtime.md) for collection modes, timing rules and a check for repeated conversions.

## Planned layers

Each layer can be used independently of the layers above it.

| Layer | Responsibility |
| --- | --- |
| 0 · Scalar | Concrete machine dtypes, scalar operations and explicit conversions |
| 1 · Storage | Allocation, automatic layout selection, lossless compression and validated serialization |
| 2 · Tensor | Standalone indices, reusable indexers, logical shape, views and operations over multidimensional data |
| 3 · Tensor-based concepts | Vectors, matrices, graphs and conversion between graph representations using indexed tensors |

## Implementation choice

The implementation remains open. Compare custom storage and kernels, ndarray, and a hybrid using borrowed views where compatible. Verify the same numerical behavior first. Measure preparation costs separately from sustained throughput, memory use and recurring conversions.
