# Wishbone API catalog

[Name index](names.md) · [Usage contracts](../contracts/api/README.md) · [AI assistant instructions](../../README.md#using-wishbone-with-an-ai-assistant)

Start here before implementing a calculation. This catalog describes the public Rust API available in this checkout. Search the [name index](names.md) for the operation, type, field, variant or constant. Follow a receiver link to see its signature and constraints. For example, searching for a dot product leads to [`inner_product` on vectors](calculate-vector.md#inner_product). For a matrix acting on a vector, call [`matrix_vector_product` on the vector](calculate-vector.md#matrix_vector_product) and pass the matrix.

Use Wishbone operations for all mathematical work. If a formula has no single method, compose the available primitives. If a necessary primitive is missing, identify the gap before implementing that part. The [contracts](../contracts/api/README.md) explain semantics and planned capabilities. A proposed method needs a matching catalog entry before you can rely on it.

[Filter the CSV catalog](api.csv) by usage, projected frequency, path and receiver. See the [reading guide](../../README.md#reading-the-api-catalog).

## Find an operation by task

| Mathematical task | Start with |
| --- | --- |
| Fit, integrate, transform or solve | [Analysis](analysis.md), [vector calculations](calculate-vector.md), [rational calculations](calculate-rational.md) |
| Search a periodic cell or match ranked pairs | [Spatial methods](spatial.md) |
| Construct a typed value or initialize an array | [`scalar!`](prelude.md#scalar-macro), [`Fill`](storage.md#fill), [`Values`](storage.md#values), [`Formula`](prelude.md#formula) |
| Address, read or edit entries | [`Axis`](prelude.md#axis), [`IndexSet`](prelude.md#indexset), [`Tensor`](prelude.md#tensor), [`SliceAccess`](prelude.md#sliceaccess), [`Indexer`](indexing-mapping.md#indexer) |
| Add, multiply or divide | [Scalar arithmetic](calculate-scalar.md#scalar_addition), [componentwise addition](calculate-tensor.md#componentwise_addition), [scalar multiplication](calculate-tensor.md#scalar_multiplication), [componentwise division](calculate-tensor.md#componentwise_division) |
| Change precision or evaluate scalar functions | [`convert`](calculate-scalar.md#convert), [`square_root`](calculate-scalar.md#square_root), [`exponential`](calculate-scalar.md#exponential), [`natural_logarithm`](calculate-scalar.md#natural_logarithm), [`sine`](calculate-scalar.md#sine) |
| Calculate lengths and vector products | [Euclidean norm](calculate-vector.md#euclidean_norm), [inner product](calculate-vector.md#inner_product), [cross product](calculate-vector.md#cross_product), [outer product](calculate-vector.md#outer_product) |
| Multiply or transform matrices | [Matrix-vector product](calculate-vector.md#matrix_vector_product), [matrix multiplication](calculate-matrix.md#matrix_multiplication), [transpose](calculate-matrix.md#transpose), [determinant](calculate-matrix.md#determinant), [trace](calculate-matrix.md#trace) |
| Sum, reduce axes or contract indices | [`Reduction`](prelude.md#reduction), [tensor reduction](calculate-tensor.md#reduce), [family reduction](calculate-family.md#reduce), [tensor contraction](calculate-tensor.md#tensor_contraction) |
| Change shape or axis order | [`reshape`](calculate-tensor.md#reshape), [`permute`](calculate-tensor.md#permute), [`broadcast`](calculate-tensor.md#broadcast), [`extract_slice`](calculate-tensor.md#extract_slice) |
| Repeat a fixed tensor formula on the caller’s clock | [`PrepareRealtime`](realtime.md#preparerealtime), [`Prepared`](realtime.md#prepared) with the [`realtime` feature](../contracts/api/realtime.md), [`Observed`](realtime.md#observed) for selective CUDA readback |
| Apply a local formula or a filter | [`map`](calculate-tensor.md#map), [`Expression`](discrete.md#expression), [`stencil`](calculate-tensor.md#stencil), [`convolution`](calculate-tensor.md#convolution), [`Boundary`](discrete.md#boundary) |
| Sample, resample or count outcomes | [`RandomStream`](random.md#randomstream), [`Draw`](random.md#draw), [distribution inputs](random.md), [`sample_from`](calculate-tensor.md#sample_from), [`CountedAssignment`](statistics.md#countedassignment) |
| Find nearby pairs or aggregate neighbor contributions | [Distance search](calculate-family.md#unordered_pairs_by_distance), [ordered reduction](calculate-family.md#ordered_neighborhood_reduction), [edge mapping](calculate-graph.md#map_edges), [`Visit`](types.md#visit) |
| Create a graph or turn it into a matrix | [`Graph`](graph.md#graph), [endpoint lookup](graph.md#endpointmap), [`represent`](calculate-graph.md#represent), [projection policies](graph-projection.md) |
| Choose execution or inspect runtime costs | [`Runtime`](runtime.md#runtime), [`RuntimeConfig`](runtime-configuration.md#runtimeconfig), [`execute_on`](types.md#calculation), [`Statistics`](runtime-statistics.md#statistics) |
| Capture, verify or restore data in memory | [`Dataset`](serialization.md#dataset), [`Snapshot`](serialization.md#snapshot), [`Restored`](serialization.md#restored), [immutable regions](serialization-region.md) |

```mermaid
flowchart TD
    A["Describe the mathematical operation"] --> B["Search path and description across all usage groups"]
    B --> C{"Direct operation available?"}
    C -->|Yes| D["Match receiver bounds, dtype, inputs and output"]
    D --> E["Check the destination and verify the declaration"]
    C -->|No| F{"Can existing operations express it?"}
    F -->|Yes| D
    F -->|No| G["Report the missing primitive"]
```

## Choose the receiver and destination

Start with `use wishbone::prelude::*;`. The application starts the runtime once. For an ordinary calculation, select the [destination](../readme/result-in.md) with [`result_in`](prelude.md#resultin), chain operations, propagate failures with `?` and call [`finish`](types.md#calculation). Match the domain and dtype of the operands. Use an explicit conversion when a different dtype is needed.

| Receiver | Operations available after `result_in` |
| --- | --- |
| Values and logical storage | [Scalar](calculate-scalar.md) · [Storage](calculate-storage.md) |
| Fixed axes and borrowed selections | [Tensor](calculate-tensor.md) · [View](calculate-view.md) · [ViewMut](calculate-viewmut.md) |
| Mathematical objects | [Vector](calculate-vector.md) · [Matrix](calculate-matrix.md) · [Family](calculate-family.md) |
| Other subjects | [Graph](calculate-graph.md) · [IntegerWeights](calculate-integerweights.md) · [CountedAssignment](calculate-countedassignment.md) |

### Compose a weighted vector update

For $y \leftarrow y + \alpha x$, look up [scalar multiplication](calculate-vector.md#scalar_multiplication) and [componentwise addition](calculate-vector.md#componentwise_addition). The first calculation preserves `x`. The second updates `y` using the declared axis pairing.

```rust
use wishbone::prelude::*;

fn main() -> wishbone::Result<()> {
    Runtime::DEFAULT.start()?;
    let axis = Axis::new(3, None);
    let x = Vector::new(axis.clone(), Fill(scalar!(Real, F64, 2.0)))?;
    let mut y = Vector::new(axis, Fill(scalar!(Real, F64, 1.0)))?;
    let alpha = scalar!(Real, F64, 3.0);

    let increment = (&x)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&alpha)?
        .finish();

    (&mut y)
        .result_in(SAME_OBJ)
        .componentwise_addition(&increment, Pairing::ALIGNED)?
        .finish();

    assert_eq!(y.read_component(Flat(1))?, scalar!(Real, F64, 7.0));
    Ok(())
}
```

## Browse by import

Use the [import guide](../contracts/api/imports.md) to choose the narrowest useful scope. The crate root exposes [errors, results and the scalar macro](root.md).

| Scope | Public modules |
| --- | --- |
| Ordinary calculations | [`wishbone::prelude`](prelude.md) |
| Through the prelude | [`parallel`](runtime-parallel.md) · [`random`](random.md) |
| Runtime subjects | [Configuration](runtime-configuration.md) · [Grants and worker limits](runtime-resources.md) · [Reports](runtime-statistics.md) · [Calibration](runtime-calibration.md) |
| Optional subjects | [`analysis`](analysis.md) · [`spatial`](spatial.md) · [`discrete`](discrete.md) · [`geometry`](geometry.md) · [`graph`](graph.md) · [`runtime`](runtime.md) · [`serialization`](serialization.md) · [`statistics`](statistics.md) |
| Optional features | [`realtime`](realtime.md) for CPU steps. Add `cuda` for `submit`, `try_complete`, `Completion`, `observe_components` and `Observed`. |
| Explicit imports | [`types`](types.md) · [`storage`](storage.md) · [`indexing`](indexing.md) · [`indexing::mapping`](indexing-mapping.md) · [`graph::projection`](graph-projection.md) · [`random::generator`](random-generator.md) · [`runtime::diagnostics`](runtime-diagnostics.md) · [`serialization::integrity`](serialization-integrity.md) · [`serialization::region`](serialization-region.md) |

## Read a signature

The `impl` header above a method lists its receiver and generic bounds. A calculation on `&T` starts with `NEW_OBJ`. An exclusive borrow `&mut T` uses `SAME_OBJ`. Some operations consume an owner and return it for rebinding. See [conversion and failure recovery](../readme/result-in.md) before using that form.

Rustdoc abbreviates type paths. Use the name index for imports. Inferred types such as `Owned`, `Slot`, `Transfer` and `Independent` describe how a chain works inside Wishbone. Let Rust infer them. The one-argument `wishbone::Result<T>` carries a Wishbone error. Two-argument signatures such as `Result<T, Failed<U>>` show a standard Rust result with a recoverable input. See the [failure contract](../contracts/api/README.md#failure-information).

## Check and measure every entry

Follow the [catalog procedure](../../benches/README.md#cover-the-public-api) to run the public API fixtures and regenerate the coverage ledger. Each calculation receiver and destination has its own signature. The ledger connects those signatures to checked scenarios and identifies entries that need a physical accelerator.

## Regenerate and check the catalog

The [generator](../../tools/api_catalog.py) reads the public module tables and item declarations in local rustdoc output. This includes macro-generated methods, public fields, enum variants, trait declarations, direct trait implementation headers and extra re-export paths. Private modules, hidden benchmark controls, compiler-generated auto traits and inherited blanket methods are outside the index. The catalog describes available calls. Numerical restrictions and device coverage still apply.

Use Python 3 with Beautiful Soup 4 and the project’s Rust toolchain. This edition was generated with Rust 1.100.1 and Beautiful Soup 4.13.5. From the repository root, run

```sh
cargo doc --locked --no-deps --lib -p wishbone --features cuda,realtime
python3 tools/api_catalog.py
python3 tools/api_catalog.py --check
```

Edit Rust documentation at the source. Keep this guide and the [usage contracts](../contracts/api/README.md) current when a workflow changes. The generated pages carry a notice at the top.
