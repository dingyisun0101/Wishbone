# Indices and tensors

[Wishbone contracts](../README.md) · [Public API](README.md)

## Indices and axes

The [prelude](imports.md) covers ordinary indexing. For custom mappings, import the needed items explicitly, for example `use wishbone::indexing::mapping::{Indexer, Mapping};`.

An `IndexSet` gives keys a shared mathematical identity. A key can be an integer, a label or an ordered tuple. A set may be described by a finite ordered list of distinct keys or an integer range with explicit bounds and step. A standalone `Index` can outlive every tensor that uses it.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| IndexSet | `new` | Key description | A new set with independent identity, even when another set uses the same keys |
| IndexSet | `members` | — | Its indices in declared order |
| IndexSet | `index` | Key | The corresponding index or a missing-key error |
| Index | `describe` | — | `IndexInfo.set` and `.key`. Equality requires both. |
| Indexer | `new` | Source axes, target axes, mapping | A reusable checked mapping from indices to logical coordinates |
| Indexer | `resolve` | Ordered indices | Canonical coordinate after checking sets and bounds |
| Indexer | `inverse` | Canonical coordinate | The unique preimage, or an error if missing, ambiguous or unavailable |
| Indexer | `compose` | Next mapping | A new mapping applying the first rule and then the next, with a checked intermediate domain |
| Indexer | `describe` | — | `IndexerInfo.source`, `.target` and `.injective` |
| Axis | `new` | Source and optional role | The source determines the extent and active ordering. |
| Axis | `describe` | — | `AxisInfo.extent`, `.indices` and `.role` |

An extent or a complete index set already specifies a valid axis. A complete set shares its ordering and lookup table with the axis. An explicit sequence may omit or reorder members. Wishbone checks for repeated indices and indices from other sets, even if their keys match.

```rust
let position = Axis::new(3, Some("component"));
let modes = IndexSet::new([-1, 0, 1])?;
let all = Axis::new(&modes, Some("mode"));
let [low, _, high] = modes.members() else { unreachable!() };
let selected = Axis::new((&modes, [high, low]), Some("mode"))?;
assert_eq!(selected.describe().extent, 2);
```

For an empty labelled axis, `indices` is `Some(&[])`. For a positional axis it is `None`. These declarations and descriptions work before runtime startup.

When constructing a tensor, vector, matrix or family from initial values, supply one explicit `Axis` for each dimension. For example, to construct a zero tensor with two positional axes, use

```rust
let zero = scalar!(Real, F64, 0.0);
let t: Tensor<Real, F64, 2> = Tensor::new(
    [Axis::new(100, None), Axis::new(200, None)],
    Fill(zero),
)?;
```

The two `None` arguments omit labels and an optional role, respectively. The shape `[100, 200]` describes the extents. It cannot replace the axes in a constructor. A labelled axis of the same extent may carry different identities or a different order.

The [formula initializer](initialization.md) uses the same explicit axes to define each entry as a function of its indices.

For a particle set $A,B,C$, `members` lists all three. An axis can use only $B,A$ and have extent two. The index for $C$ remains valid in the set, but addressing that axis by $C$ fails. See the [index module contract](../indexing.md#index-module-contract).

Request a tensor or view's mapping with `indexer(["particle", "component"])?` or `indexer([1, 2])?`. The order is the order of the indices supplied to `resolve`. To define a new rule, give `Indexer::new` labelled source axes, target axes and either `Mapping::table` in canonical source order or a function of the source indices and one-based positions. The function returns checked one-based target coordinates. For example, this rule maps positions 1 and 5 to position 1 of a four-position axis.

```rust
let periodic = Indexer::new([sites], [target], |_: [Index; 1], [i]: [usize; 1]| {
    Ok([(i - 1) % 4 + 1])
})?;
```

An indexer can use an arithmetic rule, lookup table or caller-supplied function. Arithmetic rules include translation, reversal, permutation and explicit periodicity. A functional mapping must provide a reconstructible rule or a complete mapping for lossless serialization. Identity, domain, extents and available inverse information are visible through `describe` on an axis or indexer.

### Component addresses

A component is one complete scalar in the object's domain and dtype. Reading a component of a complex matrix returns the entire complex scalar. Use `Scalar::components` on that value to inspect its real and imaginary parts.

Use `read_component` for a value and `write_component` for a checked replacement. Both take an explicit address. All five forms implement `Address<N>` for the supported order and work on tensors, vectors, matrices, families and their views. The compiler checks the number of coordinates. The receiver checks each position, identity and mapping against the visible axes.

| Constructor | Required information |
| --- | --- |
| `Canonical(coordinates)` | One position from $1$ to the extent of each logical axis |
| `Flat(position)` | One position starting at 1 in last-index-fastest order |
| `ByIndex([&particle, &component])` | One member per declared axis in axis order |
| `ByAxis([Identity(&particle), Position(2)])` | One position or mathematical identity per axis, chosen independently |
| `Mapped(&indexer, [&particle, &component])` | An indexer and the indices it accepts |

For a family of vectors with a labelled particle axis and a positional component axis, both calls below refer to the second component of the same particle.

```rust
let address = ByAxis([Identity(&particle_a), Position(2)]);
let y = positions.read_component(address)?;
positions.write_component(address, replacement)?;
```

`Position(2)` always means the second visible position. An index whose key is the integer 2 uses `Identity(&index)`. Identity lookup follows reordering and fails for inactive or unrelated indices. A failed write leaves the previous value intact. Index and indexer arguments are borrowed. A successful read returns a scalar by value.

When an operation names an axis, identify it by its one-based logical position or by a unique role. If the same set occurs twice, its identity alone cannot select an axis. The [indexing contract](../indexing.md) gives the exact position and identity rules.

## Tensors

**Tensor order is fixed and appears in the public type.** In `Tensor<Real, F64, 3>`, `Real` names the mathematical domain, `F64` names the component encoding and `3` counts the free indices. A tensor of shape $2\times3\times4$ has this order. The [axis extents](../indexing.md#mathematical-conventions) give its shape.

The entries or the expected tensor type determine the [domain and dtype](README.md#domain-and-dtype). For example, `Tensor<Complex, F64, 2>` has two axes and complex entries, even when an axis is empty. The two parts of each complex number do not add an axis. Construction requires no separate description of the entries.

The contract allows extents fixed at compile time or established at construction. The [current tensor type](../../../src/tensor.rs) carries the order at compile time and takes extents from the supplied axes. A single tensor can use both. For example, a stress tensor can specify both extents of $3\times3$ at compile time. Particle positions can specify three components at compile time and obtain the particle count $N$ at construction. Validate the supplied axes against all declared extents. Every extent stays fixed for the lifetime of that tensor.

An object whose number of axes can change would need a separate mathematical definition and type. Wishbone offers no variable-order form of `Tensor`. The storage layer can still adapt its representation freely within the logical contract.

`Tensor` owns its data. A `View` borrows it for reading. A `ViewMut` permits checked edits under an exclusive borrow. Each carries its own fixed order in its type. All three expose the same logical addressing. A caller can inspect, select and calculate from any of them. [View permissions](#structural-operations) govern logical entries. They give no access to physical buffers or control over layout.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `new` | Ordered axes, initial contents | Owned tensor. The axis count must match its order. Accept the [storage initializers](values.md#standalone-storage) or take ownership of compatible storage. |
| `describe` | — | Tensor identity, scalar type, order, axes, shape, element count, available mappings and storage description |
| `read_component` | Address | A scalar by value |
| `write_component` | Address, scalar | Replace one entry through an exclusive receiver |
| `write_slice` | Selection, source, conflict rule | Write an equal-type scalar fill or matching tensor values to the selected entries |
| `indexer` | Source axis roles or positions | Reusable mapping from the specified indices to logical coordinates. Return the composed mapping on a view. |
| `copy` | — | `NEW_OBJ` only. [Independent owned tensor](README.md#ownership-and-independent-copies) of the visible values, preserving index sets. |
| `convert` | Target component dtype | Apply the [scalar conversion rule](../scalar.md#explicit-dtype-conversion) to every component. Either destination for an owned tensor. Preserve axes, domain and component roles. A view requires `NEW_OBJ`. |
| `into_storage` | — | Consume an owned tensor and return its [logical storage](values.md#standalone-storage) and ordered axis descriptions |

Initial values use canonical flat order. For exceptions, the position can be any valid tensor address. The number of values equals the product of the extents. An axis of length zero gives an empty tensor. Reject unrepresentable sizes and incompatible source lengths.

### Structural operations

Each structural operation has two forms. Call it directly on a tensor or view to borrow a view or [select one entry](#selecting-entries). For an independent result, start a [`NEW_OBJ` chain](README.md#where-a-result-goes) and use the operation in the last column. Both forms use the same [index mapping](../indexing.md#selection-and-reshaping) and preserve the domain and dtype.

For an owned tensor `t`, the direct calls below borrow for reading. Use `(&mut t)` as the receiver to edit the source through a view. A shared borrow cannot produce a writable view. The same rule applies to vector, matrix and family slices, family members and graph attributes. A read-only restored object still rejects edits. The last column shows the step between `(&t).result_in(NEW_OBJ)` and `.finish()`.

| Operation | Direct call | Step in a `NEW_OBJ` chain |
| --- | --- | --- |
| Select members or fix indices | `t.borrow_slice(selection)?` | `.extract_slice(selection)?` |
| Reorder axes | `t.permute(order)?` | `.permute(order)?` |
| Reshape in canonical flat order | `t.reshape(axes)?` | `.reshape(axes)?` |
| Flatten to one axis | `t.flatten()?` | `.flatten()?` |
| Repeat entries along additional axes | `t.broadcast(axes, placement)?` | `.broadcast(axes, placement)?` |

A permutation includes each source axis exactly once. A reshape preserves the number of entries and requires explicit labels for any new labelled axes. Flattening is a one-axis reshape. A step that changes order, extents or the ordered axes cannot use `SAME_OBJ`. The source keeps its axes in both forms. See [the two forms of permutation](../../readme/result-in.md#when-should-i-borrow-a-view) for a worked example.

Identify axes by one-based position or unique role name for permutation, broadcast placement, reduction, trace and contraction. Broadcast placement refers to the target axes. For example, `["component"]` locates the vector axis in a family of vectors. A missing or ambiguous role fails.

Direct broadcasting always gives a read-only view because several positions can refer to one source entry. An owned broadcast lets the caller edit each repeated position independently.

#### Selecting entries

A `Selection` lists one choice per visible axis. Use the same description to borrow a slice, extract an independent slice or write a replacement. Here a row of a matrix-shaped tensor has one free index.

```rust
let row = Selection([AxisSelection::fix(2), AxisSelection::ALL]);
let view: View<_, _, 1> = t.borrow_slice(row.clone())?;
let first = view.read_component(Canonical([1]))?;

let independent: Tensor<_, _, 1> = (&t)
    .result_in(NEW_OBJ)
    .extract_slice(row.clone())?
    .finish();
t.write_slice(row, &replacement, Conflict::REJECT)?;
```

The view follows the source and must be released before a conflicting write. The independent row keeps its original values after the write. A two-axis tensor also accepts `Row`, `Column` and `Block` as selections that retain both axes. One-axis tensors accept inclusive ranges. Use [typed slices](objects.md#slicing-vectors-matrices-and-families) directly on a vector, matrix or family to preserve its mathematical interpretation. To borrow members of a family, see [indexed families](objects.md#indexed-families).

| Choice | Effect |
| --- | --- |
| `AxisSelection::ALL` | Keep the entire axis. |
| `AxisSelection::fix(index)` | Select a single position or identity and remove the axis from the result. |
| `AxisSelection::members(indices)` | Retain the specified members in the given order. A singleton collection keeps its axis. |
| `AxisSelection::range(first, last, step)` | Select positions from the first through the inclusive bound. The step must be nonzero and negative for a descending range. |

For example, fixing $i$ in $T_{ijk}$ leaves two free indices $j,k$. Restricting $i$ to a singleton leaves three. With every axis fixed, a direct read returns a wrapped scalar and a direct write gives checked access to that entry. In a `NEW_OBJ` chain, fixing every axis produces an independent `Scalar`.

Use the result type to specify how many axes remain. For a matrix-shaped tensor `t`, the following selection addresses one entry.

```rust
let cell = Selection([AxisSelection::fix(2), AxisSelection::fix(1)]);
let before: Scalar<_, _> = t.borrow_slice(cell.clone())?;
let mut entry: EntryMut<_, _> = (&mut t).borrow_slice(cell)?;
entry.write_component(replacement)?;
```

A single free axis instead gives a `View<'_, _, _, 1>` for reading or a `ViewMut<'_, _, _, 1>` for writing. A `NEW_OBJ` selection yields a `Tensor` with the requested number of free axes or a `Scalar` with none.

Selections carry surviving identities. For an unlabelled axis, positions within the selection start at 1. To address the [reshaped particle example](../indexing.md#following-an-identity-through-a-reshape), request `indexer` on the result with the original particle and component roles. Use that indexer with `Mapped` to read $(A,y)$ at its new coordinate $(3,1)$. No role is assigned to the new axes by this lookup.

A writable view must map distinct addressed entries to distinct source entries. For a bulk `write_slice` with duplicate destinations, `Conflict::REJECT` fails before mutation. `Conflict::SUM` combines the incoming values for each repeated destination in selection order and writes the combined result once. A conflicting source borrow must be resolved before mutation.

## Arithmetic

Use [`result_in` and `finish()`](README.md#where-a-result-goes) around every calculation, including `copy` and `convert` above. Calculations on a read view require `NEW_OBJ`. Arithmetic through a mutable borrow with `SAME_OBJ` preserves the receiver's type and axes. A `SAME_OBJ` dtype change requires ownership of the complete tensor. Rounding an entry is a successful conversion. If any component fails conversion, the entire step fails. A consuming call returns its input with the error. A change in [matrix structure](objects.md#editing-a-matrix) can trigger an automatic change of layout.

The methods below use [explicit index pairing](../tensor-arithmetic.md#pairing-entries). `Pairing::ALIGNED` pairs corresponding axes and matches their members by identity. `Pairing::correspondence` supplies the axis pairs and any explicit member maps. Partial overlaps require selection first. No operation introduces an implicit broadcast or dtype conversion.

| Operation | Arguments | Result |
| --- | --- | --- |
| `componentwise_addition`, `componentwise_subtraction`, `componentwise_multiplication`, `componentwise_division` | Other tensor, pairing | Either destination. Preserve the receiver's axes and order. |
| `scalar_multiplication`, `scalar_division` | `Scalar` matching the entries | Either destination. Multiply or divide every entry by the scalar. Integer division requires an exact quotient. |
| `additive_inverse`, `complex_conjugate` | — | Either destination. Negate every component or reverse the imaginary sign. Conjugating real entries preserves every bit. |
| `frobenius_norm` | — | `NEW_OBJ` only. Frobenius norm over all visible components, including both parts of complex entries. Return a real scalar in the current F32 or F64 dtype. |
| `frobenius_normalization` | — | Either destination. Divide the tensor by its finite nonzero norm. |
| `tensor_product` | Other tensor | `NEW_OBJ` only. Tensor with the left axes followed by the right axes. |
| `tensor_contraction` | Other tensor, ordered pairs of axes and any needed correspondence | `NEW_OBJ` or [`SAME_OBJ` when the result preserves the receiver's axes](#contraction-destinations). Sum over exactly those pairs. Keep unpaired left axes followed by unpaired right axes. |
| `trace` | Pair of axes, correspondence | `NEW_OBJ` only. Sum the aligned diagonal within one tensor. Keep other axes in their original order. |
| `map` | Scalar formula | Evaluate at each position |
| `stencil` | Rules in visible axis order, neighborhood formula | Evaluate signed displacements from each position |
| `convolution` | Kernel, pairs of input axis and rule | Apply centered weights along selected axes |
| `reduce` | Reduction, selected axes | `NEW_OBJ` only. Apply `Reduction::SUM`, `Reduction::PRODUCT`, `Reduction::MINIMUM` or `Reduction::MAXIMUM` over those axes. Keep the remaining axes in order. |

For a contraction, each pair can be written as `("component", "input")` for aligned members or `("component", "input", pairing)` for an explicit correspondence. Resolve each name against its own operand.

Each contracted axis participates in one pair at most. Contraction never introduces complex conjugation. Sum and product use their additive and multiplicative identities for empty ranges where defined. Extrema require an ordered scalar type and a nonempty range.

For `Reduction::SUM` and `Reduction::PRODUCT`, [integer reductions](../tensor-arithmetic.md#integer-reductions) check overflow in canonical order. [Floating-point reductions](../tensor-arithmetic.md#floating-point-reductions) can group terms for parallel execution. To obtain identical result bits across worker counts and schedules for the same inputs, numerical settings, hardware and build, enable [bitwise reproducibility](runtime.md#configuration) in the runtime configuration. The `reduce` call stays the same.

### Local arithmetic

Add `wishbone::discrete::*` when specifying a boundary rule. A pointwise `map` needs only the prelude.

Use these operations on a tensor, vector, matrix, family or view. All keep the visible axes, domain and dtype. Choose `NEW_OBJ` to produce an independent result or `SAME_OBJ` to replace the visible entries. A mutable view writes only its selected positions. Offsets follow the visible order of positions, even on a reversed, labelled or permuted axis. A family includes its membership axes. An offset of zero on those axes keeps each member independent.

`map` gives the formula its current scalar. `stencil` gives it a neighborhood. The closure runs **once** to build the formula, so a side effect in the closure happens once. The operands are scalar expressions or references to Wishbone scalars of the same domain and dtype. The vocabulary is `scalar_addition`, `scalar_subtraction`, `scalar_multiplication`, `scalar_division`, `additive_inverse` and `complex_conjugate`. Each operation keeps the declared precision and the written grouping. There is no implicit widening.

```rust
let shifted_squares = (&field)
    .result_in(NEW_OBJ)
    .map(|x| x.scalar_multiplication(&x).scalar_addition(&bias))?
    .finish();

(&mut field)
    .result_in(SAME_OBJ)
    .stencil([Boundary::PERIODIC], |x| {
        x.offset([-1]).scalar_multiplication(x.offset([1]))
            .scalar_subtraction(x.offset([0]))
    })?
    .finish();
```

All reads within a step use the input as it stood at the start of that step. A failed step publishes nothing. Earlier successful steps in the chain remain committed. Arithmetic errors report the first failing output position in canonical order.

| Boundary | If a neighbor is outside the visible domain |
| --- | --- |
| `Boundary::PRESERVE` | Keep the original entry without evaluating the formula there |
| `Boundary::PERIODIC` | Wrap each displaced position along its axis, including offsets larger than one period |
| `Boundary::ZERO` | Use a typed zero for that sample and evaluate the formula |
| `Boundary::CLAMP` | Read the nearest endpoint |
| `Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS` | Reflect about each endpoint |
| `Boundary::REFLECT_WITH_REPEATED_ENDPOINTS` | Reflect about the half-steps outside the endpoints |

Supply [one rule per participating axis](boundaries.md#discrete-boundaries). A `PRESERVE` crossing takes priority over any other rule.

`convolution` accepts a kernel tensor or view and one distinct input axis per kernel axis. Give one-based positions or role names in kernel order. Each extent must be positive and odd. The middle position is displacement zero. Unselected axes index independent slices. In two dimensions, `convolution(&kernel, [(2, Boundary::ZERO), (1, Boundary::ZERO)])` maps the first kernel axis to the second input axis and the second kernel axis to the first input axis.

For displacement $j$, the term is $x_{i-j} h_j$. Visit the weights in canonical kernel order without conjugation. Skip zero weights, take the first product as the initial sum and add each later product in turn. All-zero weights give zero where the convolution is evaluated. The full declared extent determines the preserved border even when its outer weights vanish. See [field evolution](workloads.md#field-evolution) for the rounding consequences.

### Result order and dtype

The [free indices](../tensor-arithmetic.md#operations) determine the result order. With none left, the caller receives a `Scalar`. An owned result of a different order requires `NEW_OBJ`, even when the entry count stays the same. A `SAME_OBJ` chain must preserve the original axes at every step. A [borrowed view](#structural-operations) can have fewer axes while its owner keeps all of them.

Tensor arithmetic preserves the current component dtype. There is no target dtype argument on a reduction, trace, contraction or tensor product. For example, summing over one axis of a `Tensor<Real, I8, 2>` produces a `Tensor<Real, I8, 1>`. Summing over both produces a `Scalar<Real, I8>`. An expected result type with a different dtype is a mismatch.

To calculate in another dtype, [convert](values.md#conversion-and-arithmetic) first. For a binary operation, both operands must already match when the method is called. Converting afterward changes only a successful result. See [the two orders of conversion and summation](../../readme/result-in.md#when-should-i-convert-for-a-sum).

### Contraction destinations

A valid contraction can always produce an independent result with `NEW_OBJ`. Choose `SAME_OBJ` on a writable receiver when the result preserves its domain, dtype, order and ordered axes. Compare each output axis with the receiver's axis in that position. The extent, role and kind of indexing must match. Labelled axes must use the same index set with the same active members in the same order.

The [pairing](../tensor-arithmetic.md#pairing-entries) describes the summed indices. The destination check applies to the free indices, including those supplied by the other tensor. For example, a [rotation](../../readme/result-in.md#can-a-contraction-update-the-same-tensor) can replace the summed component axis with an identical component axis. An equally long axis from a different set requires `NEW_OBJ`. A scalar result always requires `NEW_OBJ`.

Reject an incompatible `SAME_OBJ` request before writing. A [successful update](../tensor-arithmetic.md#updating-a-tensor-by-contraction) preserves the receiver's identity and operation history. It may use temporary storage.
