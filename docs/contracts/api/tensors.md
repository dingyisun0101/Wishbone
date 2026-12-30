# Indices and tensors

[Public API](README.md) · Review draft

## Indices and axes

An `IndexSet` gives keys a shared mathematical identity. A key can be an integer, a label or an ordered tuple. A set may be described by a finite ordered list of distinct keys or an integer range with explicit bounds and step. A standalone `Index` can outlive every tensor that uses it.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| IndexSet | `new` | Key description | A new set with independent identity, even when another set uses the same keys |
| IndexSet | `members` | — | Its indices in declared order |
| IndexSet | `index` | Key | The corresponding index or a missing-key error |
| Index | `describe` | — | Set identity and key. Equality requires both. |
| Indexer | `new` | Source sets, target extents, mapping | A reusable checked mapping from indices to logical coordinates |
| Indexer | `resolve` | Ordered indices | Canonical coordinate after checking sets and bounds |
| Indexer | `inverse` | Canonical coordinate | The unique preimage, or an error if missing, ambiguous or unavailable |
| Indexer | `compose` | Next mapping | A new mapping applying the first rule and then the next, with a checked intermediate domain |
| Axis | `new` | Extent, index description, optional role | A positional axis or a labelled axis with a declared set and ordered active members. Check that the active count matches the extent. |

For a particle set $A,B,C$, `members` lists all three. An axis can use only $B,A$ and have extent two. The index for $C$ remains valid in the set, but addressing that axis by $C$ fails. See the [index module contract](../indexing.md#index-module-contract).

An indexer can use an arithmetic rule, lookup table or caller-supplied function. Arithmetic rules include translation, reversal, permutation and explicit periodicity. A functional mapping must provide a reconstructible rule or a complete mapping for lossless serialization. Identity, domain, extents and available inverse information are visible through `describe` on an axis or indexer.

An `Address` is one of the following explicit forms. Several forms can be used on the same tensor.

| Constructor | Required information |
| --- | --- |
| `Address::canonical(coordinates)` | One position from $1$ to the extent of each logical axis |
| `Address::flat(position)` | One position starting at 1 in last-index-fastest order |
| `Address::by_index(indices)` | One member per declared axis in axis order |
| `Address::mapped(indexer, indices)` | An indexer and the indices it accepts |

When an operation names an axis, identify it by its one-based logical position or by a unique role. If the same set occurs twice, its identity alone cannot select an axis. The [indexing contract](../indexing.md) gives the exact position and identity rules.

## Tensors

**Tensor order is fixed and appears in the public type.** In `Tensor<Real, F64, 3>`, `Real` names the mathematical domain, `F64` names the component encoding and `3` counts the free indices. A tensor of shape $2\times3\times4$ has this order. The [axis extents](../indexing.md#mathematical-conventions) give its shape.

The entries or the expected tensor type determine the [domain and dtype](README.md#domain-and-dtype). For example, `Tensor<Complex, F64, 2>` has two axes and complex entries, even when an axis is empty. The two parts of each complex number do not add an axis. Construction requires no separate description of the entries.

Each extent can be specified at compile time or established at construction. A single tensor can use both. For example, a stress tensor can specify both extents of $3\times3$ at compile time. Particle positions can specify three components at compile time and obtain the particle count $N$ at construction. Validate the supplied axes against all declared extents. Every extent stays fixed for the lifetime of that tensor.

An object whose number of axes can change would need a separate mathematical definition and type. Wishbone offers no variable-order form of `Tensor`. The storage layer can still adapt its representation freely within the logical contract.

`Tensor` owns its data. A `View` borrows it for reading. A `ViewMut` permits checked edits under an exclusive borrow. Each carries its own fixed order in its type. All three expose the same logical addressing. A caller can inspect, select and calculate from any of them. [View permissions](#structural-operations) govern logical entries. They give no access to physical buffers or control over layout.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `new` | Ordered axes, initial contents | Owned tensor. The axis count must match its order. Accept the [storage initializers](values.md#standalone-storage) or take ownership of compatible storage. |
| `describe` | — | Tensor identity, scalar type, order, axes, shape, element count, available mappings and storage description |
| `read` | Address | A scalar by value |
| `write` | Address, scalar | Replace one entry through an exclusive receiver |
| `assign` | Selection, source, conflict rule | Write an equal-type scalar fill or matching tensor values to the selected entries |
| `indexer` | Source axis roles or positions | Reusable mapping from the specified indices to logical coordinates. Return the composed mapping on a view. |
| `copy` | — | `NEW_OBJ` only. [Independent owned tensor](README.md#ownership-and-independent-copies) of the visible values, preserving index sets. |
| `convert` | Target component dtype | Apply the [scalar conversion rule](../scalar.md#explicit-dtype-conversion) to every component. Either destination for an owned tensor. Preserve axes, domain and component roles. A view requires `NEW_OBJ`. |
| `into_storage` | — | Consume an owned tensor and return its [logical storage](values.md#standalone-storage) and ordered axis descriptions |

Initial values use canonical flat order. For exceptions, the position can be any valid tensor address. The number of values equals the product of the extents. An axis of length zero gives an empty tensor. Reject unrepresentable sizes and incompatible source lengths.

### Structural operations

A `Selection` lists one choice per axis.

| Choice | Effect |
| --- | --- |
| `AxisSelection::ALL` | Keep the entire axis. |
| `AxisSelection::fix(index)` | Select a single position or identity and remove the axis from the result. |
| `AxisSelection::members(indices)` | Retain the specified members in the given order. A singleton collection keeps its axis. |
| `AxisSelection::range(first, last, step)` | Select positions from the first through the inclusive bound. The step must be nonzero and negative for a descending range. |

For example, fixing $i$ in $T_{ijk}$ gives a view of order two indexed by $j,k$. Restricting $i$ to a singleton gives a view of order three. Flattening gives a view of order one. The source keeps all three axes in every case. Even a writable view permits changes only to the selected entries.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `select` | Selection, `Access::READ` or `Access::WRITE` | A read view or an exclusive writable view. With every axis fixed, read returns a scalar and write gives checked access to that entry. |
| `permute` | Ordered axis permutation, access | View with each original axis present exactly once |
| `reshape` | New axes, access | View with the same entry count and flat order. New labels must be supplied explicitly. |
| `flatten` | Access | The one-axis case of reshape in canonical order |
| `broadcast` | Result axes, placement of each source axis | Read view that repeats values along the specified additional axes |

Selections carry surviving identities. For an unlabelled axis, positions within the selection start at 1. To address the [reshaped particle example](../indexing.md#following-an-identity-through-a-reshape), request `indexer` on the resulting view with the original particle and component roles. Use that indexer with `Address::mapped` to read $(A,y)$ at its new coordinate $(3,1)$. No role is assigned to the new axes by this lookup.

A writable view must map distinct addressed entries to distinct source entries. For a bulk `assign` with duplicate destinations, `Conflict::REJECT` fails before mutation. `Conflict::SUM` combines the incoming values for each repeated destination in selection order and writes the combined result once. A conflicting source borrow must be resolved before mutation.

## Arithmetic

Use [`result_in` and `finish()`](README.md#where-a-result-goes) around every calculation, including `copy` and `convert` above. A read view requires `NEW_OBJ`. Arithmetic through a mutable borrow with `SAME_OBJ` preserves the receiver's type and axes. A `SAME_OBJ` dtype change requires ownership of the complete tensor. Rounding an entry is a successful conversion. If any component fails conversion, the entire step fails. A consuming call returns its input with the error. A change in [matrix structure](objects.md#editing-a-matrix) can trigger an automatic change of layout.

The methods below use [explicit index pairing](../tensor-arithmetic.md#pairing-entries). `Pairing::ALIGNED` pairs corresponding axes and matches their members by identity. `Pairing::correspondence` supplies the axis pairs and any explicit member maps. Partial overlaps require selection first. No operation introduces an implicit broadcast or dtype conversion.

| Operation | Arguments | Result |
| --- | --- | --- |
| `add`, `subtract`, `componentwise_multiply` | Other tensor, pairing | Either destination. Preserve the receiver's axes and order. |
| `scale` | `Scalar` matching the entries | Either destination. Apply scalar multiplication to each entry. |
| `tensor_product` | Other tensor | `NEW_OBJ` only. Tensor with the left axes followed by the right axes. |
| `contract` | Other tensor, ordered pairs of axes and any needed correspondence | `NEW_OBJ` only. Sum over exactly those pairs. Keep unpaired left axes followed by unpaired right axes. |
| `trace` | Pair of axes, correspondence | `NEW_OBJ` only. Sum the aligned diagonal within one tensor. Keep other axes in their original order. |
| `reduce` | Reduction, selected axes | `NEW_OBJ` only. Apply `Reduction::SUM`, `Reduction::PRODUCT`, `Reduction::MINIMUM` or `Reduction::MAXIMUM` over those axes. Keep the remaining axes in order. |

The [free indices](../tensor-arithmetic.md#operations) determine the result order. With none left, the caller receives a `Scalar`. A calculation that changes order requires `NEW_OBJ`, even if the total entry count happens to stay the same. A `SAME_OBJ` chain must preserve the original axes at every step.

Each contracted axis participates in one pair at most. Contraction never introduces complex conjugation. Sum and product use their additive and multiplicative identities for empty ranges where defined. Extrema require an ordered scalar type and a nonempty range.
