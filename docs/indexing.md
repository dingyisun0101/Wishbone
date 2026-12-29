# Indices and indexers

An **Index** identifies a member of a mathematical index set. A caller can define, compare and retain indices independently of any tensor. Two indices identify the same member when they belong to the same set and have equal keys. A particle labelled `B` and a detector labelled `B` belong to different sets.

An **Indexer** maps an index to a logical coordinate on an axis or across several axes. The caller can reuse an indexer wherever the same mapping applies. Storage determines how to access the value at the resulting coordinate.

## One identity across tensors

Consider particles `A` and `B` and spatial components `x`, `y` and `z`. The particle index `B` identifies a particle. The pair `(B, x)` belongs to the product of the particle and component sets and selects one element in each tensor.

Both tensors have shape (2, 3) and column order `x, y, z`. They share the component indexer and use different particle indexers.

| Tensor | Logical row order | Index | Canonical coordinate | Flat position |
| --- | --- | --- | --- | ---: |
| Position | A, B | (B, x) | (1, 0) | 3 |
| Velocity | B, A | (B, x) | (0, 0) | 0 |

Using row 1 in both tensors would pair the position of B with the velocity of A. Using the shared particle index selects B in both.

## Addressing an element

The caller can specify an index directly for one operation or supply a reusable indexer. Several conventions can coexist without switching a tensor-wide mode or copying tensor values.

| Convention | Meaning | Example for the position tensor |
| --- | --- | --- |
| Canonical | One zero-based coordinate per axis, in logical axis order | (1, 0) |
| Flat | Zero-based enumeration of the logical shape, with the last axis varying fastest | 3 |
| Custom | An explicit mapping from the caller's index set to logical coordinates | (B, x), or (2, 1) with one-based coordinates |

Custom indexers can use arithmetic, lookup tables or caller-defined functions. They can compose, for example by mapping particle labels to rows and reversing the component order. Canonical and flat access must work without constructing or consulting a custom mapping.

## What remains stable

- A [physical layout change](../README.md#automatic-layout-changes) preserves every logical coordinate, flat position and index mapping. Flat positions count logical elements, even when the underlying storage is compressed or split across buffers.
- A logical row permutation changes which particle occupies each position. Carry the particle mapping through the permutation or require a compatible replacement before using particle indices again. A positional index continues to select the specified position.
- A selection can omit a particle without changing its identity. Looking up that particle in the selection fails. The index remains usable in other tensors containing the particle.

## Invalid indices and collisions

Report a mismatched index set, missing key, incompatible mapping or out-of-bounds coordinate explicitly. Apply wrapping only through an indexer that specifies it.

Distinct indices can select the same element. For example, a periodic indexer with period four maps both 1 and 5 to coordinate 1. The indices remain distinct. A reverse lookup can return a single index only when the inverse is unique. If a bulk write targets the same element more than once, require an explicit conflict rule or reject the write before changing any values.
