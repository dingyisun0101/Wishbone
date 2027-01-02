# Public imports and scope

[Public API](README.md) · [Internal module boundaries](../architecture.md) · [Implementation status](../implementation-plan.md#implementation-status)

**Approved import contract.** Use one prelude for ordinary calculations, add subjects as needed and name specialized items explicitly. The [public modules](../../../src/lib.rs) export each implemented subject separately. Use the [sampling reference](randomness.md) for current coverage.

## Ordinary calculations

```rust
use wishbone::prelude::*;

fn main() -> wishbone::Result<()> {
    Runtime::DEFAULT.start()?;
    let axis = Axis::new(3, None);
    let one = scalar!(Real, F64, 1.0);
    let two = scalar!(Real, F64, 2.0);
    let mut x = Vector::new(axis, Fill(one))?;

    (&mut x)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&two)?
        .finish();

    assert_eq!(x.read_component(Flat(1))?, two);
    Ok(())
}
```

Keep the vocabulary needed to construct, address and calculate with the basic objects together. Every supported dtype belongs here so changing precision never requires a different import.

| Responsibility | Prelude contents |
| --- | --- |
| Shared modules | `parallel` for independent jobs and `random` for sampling. Call `parallel::map` or `random::Seed` with the module name. |
| Startup | `Runtime` for default startup and access to the shared runtime |
| Scalar values | `scalar!`, `Scalar`, `Real`, `Complex` and every [component dtype](../scalar.md) |
| Mathematical objects | `Tensor`, `Vector`, `Matrix`, `Family` |
| Construction | `Fill`, `Values` and [`Formula`](initialization.md) |
| Indices and addressing | `Index`, `IndexSet`, `Axis`, `Canonical`, `Flat`, `ByIndex` |
| Selection and borrowing | `Selection`, `AxisSelection`, `Member`, `View`, `ViewMut` |
| Calculation | `NEW_OBJ`, `SAME_OBJ`, `Pairing`, `Reduction`, `Conjugation`, `Transpose`, `Property` |
| Method availability | Traits needed by ordinary calls, including `ResultIn` for destinations and the appropriate borrowing traits for each receiver |

Use `wishbone::Result<T>` and `wishbone::Error` explicitly. Leave the application's own `Result` and `Error` in scope. See [failure information](README.md#failure-information) for consuming calls.

## Optional subjects

Import a subject by name when working across disciplines. Use `use wishbone::{prelude::*, analysis, graph, spatial};` and qualify `analysis::Direction` and `graph::Direction`, `analysis::Variance` and `random::Variance`, or `spatial::Cartesian` and `random::Cartesian`. Import a trait explicitly when a receiver requires it. Inside a single subject you can also import its contents with `::*`.

| Import | Scope |
| --- | --- |
| `wishbone::analysis` | Fourier plans, statistical estimators, solvers and grids |
| `wishbone::spatial` | Cartesian geometry, neighbor searches and matchings |
| `wishbone::random` | [Streams, seeds, draws, distributions and sampling](randomness.md) |
| `wishbone::graph::*` | [Graphs](graphs.md), direction, arity, edges, vertices, traversal and attributes |
| `wishbone::geometry::*` | [Distance and neighborhood selection](distance-pairs.md), spatial intervals and their boundary conventions |
| `wishbone::discrete::*` | [Discrete boundaries](boundaries.md#discrete-boundaries), stencil and convolution conventions |
| `wishbone::statistics::*` | [Histograms and counted assignments](histograms.md) and other mathematical statistics |
| `wishbone::serialization::*` | [Datasets, snapshots, capture and reconstruction](datasets.md) |
| `wishbone::realtime::*` | [Prepared steps](realtime.md) with `realtime`. Add `cuda` for device execution and nonblocking completion |
| `wishbone::runtime::*` | [Execution policy](runtime.md), resources, reproducibility and monitoring |

`runtime::*` covers setup. Use `runtime::configuration` for policy, `runtime::resources` for worker controls and grants, `runtime::statistics` for reports, `runtime::diagnostics` for event details and `runtime::calibration` to compare alternatives. `runtime::parallel` is available as `parallel` through the prelude. Mathematical statistics describe the data. Observing runtime costs requires no import from `statistics`. Application startup happens once, even when different modules use different subjects.

## Explicit specialist imports

Import the relevant item from its subject when a calculation depends on a specific representation, mapping, generator or diagnostic. For example, only the module projecting a graph needs to describe how it counts loops.

```rust
use wishbone::{prelude::*, graph::*};
use wishbone::graph::projection::{LoopCount, Projection};
```

| Namespace | Examples of explicitly named items |
| --- | --- |
| `graph::projection` | `Projection`, `LoopCount`, incidence conventions and information loss |
| `random::generator` | `Generator` and [explicit generator coordinates](randomness.md#explicit-generator-coordinates) |
| `serialization::integrity` | `ManifestDigest` and `Verification` |
| `serialization::region` | `ImmutableRegion` and `Parts` |
| `runtime::diagnostics` | `Event`, `LayoutChanges` and `GpuUsage` |
| `indexing::mapping` | `Indexer`, `Mapping` and custom correspondence construction |
| `storage` | Standalone `Storage`, `Exceptions`, `Layout` and `StorageInfo` |
| `types` | Generic bounds and named descriptions such as `Domain`, `DType`, `TensorInfo` and `MatrixInfo` |

Keep specialist names out of the prelude and subject wildcard exports. Explicit imports are the documented convention. Rust callers can still choose how to import items from a public submodule. Storage access remains [logical and typed](values.md#standalone-storage). Raw buffers, device handles internal to a kernel and backend library types stay private.

## Adding or moving a public name

1. Give each symbol one documented home. Re-export selected names deliberately. Keep implementation modules private and avoid forwarding the entire crate root. A new public item never enters the prelude automatically.
2. Use the prelude for the shared vocabulary above. Place other widely useful operations in their subject. Put specialist controls under the subject that owns their meaning. Record the import beside the operation. Adding a namespace does not add a second spelling of an operation.
3. Keep choices on their types, such as `Pairing::ALIGNED`, `Reduction::SUM` and `Property::SYMMETRIC`. Preserve the [destination constants](README.md#argument-names) and the [runtime setup vocabulary](runtime.md#configuration) in their respective scopes.
4. Enable optional capabilities in Cargo. Imports only bring the enabled names and traits into scope. For example, importing `runtime::*` neither compiles the CUDA backend nor selects a device. No import changes dtype, rounding, result identity, layout or execution.
5. Check external callers with the prelude alone, each subject with the prelude, and all available subjects together. Exercise actual names and methods so ambiguous wildcard imports are diagnosed. Check that application error aliases coexist, that specialist names need their own import and that private internals remain unreachable. Repeat with each supported feature set.
