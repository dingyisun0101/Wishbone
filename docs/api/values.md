# Scalar values and storage

[Public API](README.md) · Review draft

## Value types

`DType` identifies the representation of one component. Choose a named encoding from the [component table](../../README.md#component-dtypes). A width alone cannot distinguish the two 16-bit floating-point formats or the 8-bit formats. A pointer-sized integer retains its original width on export.

`ValueType` describes one logical entry. It combines a `DType` with a component interpretation. The initial choices are `Single`, `CartesianComplex` and `Components` with a positive count. A Cartesian complex value carries real and imaginary components in that order. An arbitrary pair of components acquires complex arithmetic only through an explicit interpretation.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| DType | `describe` | — | Component family, width, signedness where applicable and exact encoding |
| ValueType | `new` | Component dtype, interpretation | Validated value type with a fixed component count |
| ValueType | `describe` | — | Component dtype, count and interpretation |
| Scalar | `new` | Value type, components | One owned value. Components must already match the specified encoding and count. |
| Scalar | `value_type` | — | Exact value type |
| Scalar | `components` | — | Ordered component values in their original encoding, including their bit patterns |
| Scalar | `convert` | Target component dtype, conversion rule | New scalar with the original component interpretation |
| Scalar | `add`, `subtract`, `multiply`, `divide` | Other scalar | Either destination. Both operands must have the same value type and a defined arithmetic interpretation. |

`Components` accepts typed component data without assigning a mathematical domain. To supply an exact non-native encoding, provide its bit pattern together with the encoding tag. Reject malformed component lengths. Computation support is observable through [`Runtime.support`](runtime.md#capabilities-and-execution).

### Conversion and arithmetic

The proposed conversion rules are `Exact` and `Round`. Exact conversion fails on a loss of precision or range. Round requires a named direction, chosen from nearest with ties to even, toward zero, toward positive infinity or toward negative infinity. Reject an out-of-range result. Changing the number or meaning of components requires a separate interpretation.

For integer arithmetic, report overflow, division by zero and a nonintegral quotient. For floating-point operations, follow the declared format's numerical rules. Arithmetic on an unsupported format or interpretation returns `Unsupported`. Compatible software emulation is automatic and preserves the requested computation type.

## Standalone storage

`Storage` holds a known number of logical entries. Its public positions run from 1 through the length. A zero-length store has no valid position. It can be used directly without constructing a tensor.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `new` | Value type, length, initial contents | Owned storage. Choose `Fill` with a scalar, `Values` in order or `Exceptions` with a background and position–value pairs. |
| `describe` | — | Identity, value type, logical length, current storage category and occupied bytes |
| `read` | Position | One scalar by value, including a background value where applicable |
| `write` | Position, scalar | Replace one entry with exclusive access. Preserve the value type. |
| `fill` | Scalar | Replace all logical values with exclusive access. Preserve the length. |
| `access` | Access request | A temporary guard permitting the requested direct access while it lives |
| `copy` | — | Independent owned storage with a new identity |

`Values` transfers compatible owned data. Its count must match the length. `Exceptions` requires unique, valid positions. All supplied values, including a background, must match the declared type. Empty contents are valid for length zero. No constructor makes uninitialized values readable.

An access request specifies `Read` or `Write` and the needed arrangement. `Values` requests contiguous logical values. `Component` requests one specified component contiguously. For tensors, include the required logical axis order. Write access requires an exclusive borrow. The returned `Access` guard exposes the length, encoding, order and borrowed slice with the requested permissions. Release it to end the borrow. A mathematical wrapper can restrict this request to preserve its guarantees.

The caller specifies the required access. [Automatic storage selection](../storage.md) chooses the representation and can change it during the request. If the request conflicts with a live borrow or cannot be satisfied within the available memory, report the conflict or resource failure without invalidating existing access.
