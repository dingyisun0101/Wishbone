# Scalar values and storage

[Public API](README.md) · Review draft

## Scalars

**Every numerical value uses a Wishbone wrapper.** Callers supply and receive `Scalar` values, including individual components, collection elements and the results of reads. A raw primitive, a slice of primitives or an implicit conversion from either is never a valid substitute. This rule holds even for the simplest single-component native arithmetic.

`DType` identifies the representation of one component. Choose a named encoding from the [component table](../../README.md#component-dtypes). A width alone cannot distinguish the two 16-bit floating-point formats or the 8-bit formats. A pointer-sized integer retains its original width on export.

Declare the scalar directly. Wishbone derives its [internal description](../scalar.md#one-entry) from the scalar's type. The proposed literal syntax uses the same form for ordinary and complex numbers.

| Literal | Meaning |
| --- | --- |
| `scalar!(F64, 3.0)` | One binary64 scalar |
| `scalar!(Complex<F64>, 3.0, 4.0)` | One complex scalar $3+4i$ with binary64 components |

Two separate `F64` values remain two values. Only an explicit complex declaration gives them real and imaginary roles. Numerals belong to the literal syntax. Arithmetic methods require wrapped values. An exact bit-pattern literal must identify its encoding and match its width.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| DType | `describe` | — | Component family, width, signedness where applicable and exact encoding |
| Scalar | `new` | Ordered single-component `Scalar` values | One owned scalar of the requested type. Check the component count and encoding. |
| Scalar | `components` | — | Ordered single-component `Scalar` values preserving every component bit |
| Scalar | `convert` | Target component dtype, conversion rule | New only. Return a `Scalar` with the original component interpretation. |
| Scalar | `add`, `subtract`, `multiply`, `divide` | Other `Scalar` | Either destination. Both operands must have the same scalar type and a defined arithmetic interpretation. |

For existing wrapped components, the result type of `Scalar.new` determines their meaning. A complex scalar takes its real part first and imaginary part second. An ordered group of components without a declared arithmetic interpretation supports exact storage and retrieval. Its length alone never selects an arithmetic operation.

### Conversion and arithmetic

For wrapped scalars `x`, `y` and `z`, both [destinations](README.md#where-a-result-goes) use the same sequence to calculate $(x+y)z$.

| Caller expression | Effect on success |
| --- | --- |
| `(&x).result_in(NEW).add(&y)?.multiply(&z)?.finish()` | Return a new `Scalar` and preserve `x`. |
| `(&mut x).result_in(SELF).add(&y)?.multiply(&z)?.finish()` | Update `x` and return `()`. |

The same rule applies to a single step. `x.add(&y)` omits the destination. `(&x).result_in(NEW).add(2.0)?.finish()` supplies a raw number. Both are invalid. A conversion always starts or continues a New chain.

The proposed conversion rules are `Exact` and `Round`. Exact conversion fails on a loss of precision or range. Round requires a named direction, chosen from nearest with ties to even, toward zero, toward positive infinity or toward negative infinity. Reject an out-of-range result. Changing the number or meaning of components requires a separate interpretation.

For integer arithmetic, report overflow, division by zero and a nonintegral quotient. For floating-point operations, follow the declared format's numerical rules. Arithmetic on an unsupported format or interpretation returns `Unsupported`. Compatible software emulation is automatic and preserves the requested computation type. Inspect the computation dtype and any emulation in the [`Operations` report](runtime.md#statistics).

## Standalone storage

`Storage` holds a known number of logical entries. Its public positions run from 1 through the length. A zero-length store has no valid position. It can be used directly without constructing a tensor.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `new` | Length, initial contents | Owned storage. Choose `Fill` with a scalar, `Values` in order or `Exceptions` with a background and position–value pairs. |
| `describe` | — | Identity, scalar type, logical length, current storage category and occupied bytes |
| `read` | Position | One scalar by value, including a background value where applicable |
| `write` | Position, scalar | Replace one entry with exclusive access. Preserve the scalar type. |
| `fill` | Scalar | Replace all logical values with exclusive access. Preserve the length. |
| `access` | Access request | A temporary guard permitting the requested direct access while it lives |
| `copy` | — | New only. Independent owned storage with a new identity. |

Infer the scalar type from the typed inputs or the expected `Storage` type. If neither determines it, specify the type once, for example `Storage<F64>` for an empty store. Never infer a type from the numerical magnitude, length or physical layout.

`Values` transfers a compatible collection of `Scalar` values. Its count must match the length. `Exceptions` requires unique, valid positions. All supplied values, including a background, must match the declared type. Empty contents are valid for length zero. No constructor makes uninitialized values readable.

An access request specifies `Read` or `Write` and the needed arrangement. `Values` requests contiguous logical values. `Component` requests one specified component contiguously. For tensors, include the required logical axis order. Write access requires an exclusive borrow. The returned `Access` guard exposes the length, encoding, order and a borrowed slice of wrapped logical values or single-component scalars with the requested permissions. Release it to end the borrow. A mathematical wrapper can restrict this request to preserve its guarantees.

The caller specifies the required access. [Automatic storage selection](../storage.md) chooses the representation and can change it during the request. If the request conflicts with a live borrow or cannot be satisfied within the available memory, report the conflict or resource failure without invalidating existing access.
