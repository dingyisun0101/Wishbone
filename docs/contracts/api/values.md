# Scalar values and storage

[Public API](README.md) · Review draft

## Scalars

**Every numerical value uses a Wishbone wrapper.** Callers supply and receive `Scalar` values, including individual components, collection elements and the results of reads. A raw primitive, a slice of primitives or an implicit conversion from either is never a valid substitute. This rule holds even for the simplest single-component native arithmetic.

`DType` identifies the representation of one component. Choose a named encoding from the [component table](../../../README.md#component-dtypes). A width alone cannot distinguish the two 16-bit floating-point formats or the 8-bit formats. A pointer-sized integer retains its original width through serialization.

Declare the scalar directly with [domain and dtype](README.md#domain-and-dtype) as separate parameters. Wishbone derives its [internal description](../scalar.md#one-entry) from that pair. The literal follows the same parameter order as the result type.

| Literal | Result type | Meaning |
| --- | --- | --- |
| `scalar!(Real, F64, 3.0)` | `Scalar<Real, F64>` | The real number $3$ in binary64 |
| `scalar!(Complex, F64, 3.0, 4.0)` | `Scalar<Complex, F64>` | The complex number $3+4i$ with binary64 components |

Two real scalars remain separate until the caller constructs a complex value. A complex scalar whose imaginary part is zero keeps its domain. Numerals belong to the literal syntax. Arithmetic methods require wrapped values. An exact bit-pattern literal must identify its encoding and match its width.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| DType | `describe` | — | Component family, width, signedness where applicable and exact encoding |
| Scalar | `new` | Ordered single-component `Scalar` values | One owned scalar of the requested type. Check the component count and encoding. |
| Scalar | `components` | — | Ordered single-component `Scalar` values preserving every component bit |
| Scalar | `convert` | Target component dtype | Either destination. Preserve the domain and component roles. A `SAME_OBJ` dtype change takes ownership. |
| Scalar | `add`, `subtract`, `multiply`, `divide` | Other `Scalar` | Either destination. Both operands must match in domain and dtype and support the operation. |

For existing wrapped components, the result type of `Scalar.new` determines their meaning. A complex scalar takes its real part first and imaginary part second. An ordered group of components without a declared arithmetic interpretation supports exact storage and retrieval. Its length alone never selects an arithmetic operation.

### Conversion and arithmetic

For wrapped scalars `x`, `y` and `z`, both [destinations](README.md#where-a-result-goes) use the same sequence to calculate $(x+y)z$.

| Caller expression | Effect on success |
| --- | --- |
| `(&x).result_in(NEW_OBJ).add(&y)?.multiply(&z)?.finish()` | Return a new `Scalar` and preserve `x`. |
| `(&mut x).result_in(SAME_OBJ).add(&y)?.multiply(&z)?.finish()` | Update `x` and return `()`. |

The same rule applies to a single step. `x.add(&y)` omits the destination. `(&x).result_in(NEW_OBJ).add(2.0)?.finish()` supplies a raw number. Both are invalid. Ordinary arithmetic requires identical domain and dtype parameters at compile time and preserves both at every step. Even an exact widening requires an explicit conversion.

**Agreed for 0.0.1.** `convert` takes only the target dtype. The [same numerical rule](../scalar.md#explicit-dtype-conversion) applies to both destinations. Preserve each value exactly when possible. Round in-range values to nearest with ties to even when necessary. An out-of-range value or unsupported special value returns `Conversion`. There is no rounding option.

For a `Scalar<Real, F32>` named `x`, the following alternatives both return a `Scalar<Real, F64>`.

| Caller expression | Identity and ownership |
| --- | --- |
| `let y = (&x).result_in(NEW_OBJ).convert(F64)?.finish();` | Keep `x` unchanged. Give `y` independent identity. |
| `let x = x.result_in(SAME_OBJ).convert(F64)?.finish();` | Take ownership and bind the converted object again. On failure, return the input with the error. |

See [when conversion rounds](../../readme/result-in.md#when-does-conversion-round) for examples. Changing the number or meaning of components requires a separate interpretation.

For integer arithmetic, the affected method [returns an arithmetic error](README.md#failure-information) directly on overflow, division by zero or a nonintegral quotient. Never wrap, saturate or truncate a failed result. For floating-point operations, follow the declared format's numerical rules. Arithmetic on an unsupported format or interpretation returns `Unsupported`. Compatible software emulation is automatic and preserves the requested computation type. Inspect the computation dtype and any emulation in the [`Report::OPERATIONS` report](runtime.md#statistics).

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
| `copy` | — | `NEW_OBJ` only. Independent owned storage with a new identity. |

Infer the domain and dtype from the typed inputs or the expected `Storage` type. For example, a fill with `Scalar<Real, F64>` determines both. An empty store with no other type information requires a declaration such as `Storage<Real, F64>`. Never infer either parameter from numerical magnitude, length or physical layout.

`Values` transfers a compatible collection of `Scalar` values. Its count must match the length. `Exceptions` requires unique, valid positions. All supplied values, including a background, must match the declared type. Empty contents are valid for length zero. No constructor makes uninitialized values readable.

An access request specifies a permission and an arrangement. For tensors, include the required logical axis order.

| Argument | Choices |
| --- | --- |
| Permission | `Access::READ` allows observation. `Access::WRITE` requires an exclusive borrow. |
| Arrangement | `Arrangement::VALUES` requests contiguous logical values. `Arrangement::component(role)` requests one component contiguously. |

The returned `Access` guard exposes the length, encoding, order and a borrowed slice of wrapped logical values or single-component scalars with the requested permissions. Release it to end the borrow. Before granting `Access::WRITE`, Wishbone [expands storage as needed](../storage.md#expanding-structured-storage) so each selected entry can change independently.

The caller specifies the access needed for the duration of the guard. Only Wishbone selects the underlying layout. [Automatic storage selection](../storage.md) chooses the representation and can change it during the request. Report a conflicting live borrow directly. For a memory shortage, apply the [runtime's waiting rules](runtime.md#waiting-for-memory). Preserve existing access in both cases.
