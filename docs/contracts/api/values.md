# Scalar values and storage

[Wishbone contracts](../README.md) · [Public API](README.md)

## Scalars

**Every numerical value uses a Wishbone wrapper.** Callers supply and receive `Scalar` values, including individual components, collection elements and the results of reads. A raw primitive, a slice of primitives or an implicit conversion from either is never a valid substitute. This rule holds even for the simplest single-component native arithmetic.

`DType` identifies the representation of one component. Choose a named encoding from the [component table](../../readme/dtype.md#component-dtypes). A width alone cannot distinguish the two 16-bit floating-point formats or the 8-bit formats. A pointer-sized integer retains its original width through serialization.

Declare the scalar directly with [domain and dtype](README.md#domain-and-dtype) as separate parameters. Wishbone derives its [internal description](../scalar.md#one-entry) from that pair. The literal follows the same parameter order as the result type. Use `?` to propagate setup or encoding errors, for example `let dt = scalar!(Real, F64, 0.5)?;`. The table gives the successful value type.

| Literal | Result type | Meaning |
| --- | --- | --- |
| `scalar!(Real, F64, 3.0)?` | `Scalar<Real, F64>` | The real number $3$ in binary64 |
| `scalar!(Complex, F64, 3.0, 4.0)?` | `Scalar<Complex, F64>` | The complex number $3+4i$ with binary64 components |

Two real scalars remain separate until the caller constructs a complex value. A complex scalar whose imaginary part is zero keeps its domain. Numerals belong to the literal syntax. Arithmetic methods require wrapped values.

The [literal implementation](../../../src/scalar.rs) accepts ordinary numerals for integer dtypes, `F32` and `F64`. Use explicit bits for the other encodings. Interpret a supported floating-point numeral directly in its declared component dtype at compile time. Constructing the wrapped value is fallible and requires runtime setup. When an in-range numeral falls between representable values, round to nearest with ties to even. For example, `scalar!(Real, F32, 16777217.0)?` represents 16,777,216. An exact bit-pattern literal must identify its encoding and fit its width, as in `scalar!(Real, F16, bits 0x3c00)?`.

| Owner | Operation | Arguments | Result |
| --- | --- | --- | --- |
| DType | `describe` | — | Component family, width, signedness where applicable and exact encoding |
| Scalar | `new` | Ordered single-component `Scalar` values | One owned scalar of the requested type. Check the component count and encoding. |
| Scalar | `components` | — | Ordered single-component `Scalar` values preserving every component bit |
| Scalar | `convert` | Target component dtype | Either destination. Preserve the domain and component roles. A `SAME_OBJ` dtype change takes ownership. |
| Scalar | `additive_inverse`, `complex_conjugate` | — | Either destination. Reverse every component sign or just the imaginary sign. |
| Scalar | `scalar_addition`, `scalar_subtraction`, `scalar_multiplication`, `scalar_division` | Other `Scalar` | Either destination. Both operands must match in domain and dtype and support the operation. |

For existing wrapped components, the result type of `Scalar.new` determines their meaning. A complex scalar takes its real part first and imaginary part second. An ordered group of components without a declared arithmetic interpretation supports exact storage and retrieval. Its length alone never selects an arithmetic operation.

### Conversion and arithmetic

For wrapped scalars `x`, `y` and `z`, both [destinations](README.md#where-a-result-goes) use the same sequence to calculate $(x+y)z$.

| Caller expression | Effect on success |
| --- | --- |
| `(&x).result_in(NEW_OBJ).scalar_addition(&y)?.scalar_multiplication(&z)?.finish()` | Return a new `Scalar` and preserve `x`. |
| `(&mut x).result_in(SAME_OBJ).scalar_addition(&y)?.scalar_multiplication(&z)?.finish()` | Update `x` and return `()`. |

The same rule applies to a single step. `x.scalar_addition(&y)` omits the destination. `(&x).result_in(NEW_OBJ).scalar_addition(2.0)?.finish()` supplies a raw number. Both are invalid. Ordinary arithmetic requires identical domain and dtype parameters at compile time and preserves both at every step. Even an exact widening requires an explicit conversion.

`convert` takes only the target dtype. The [same numerical rule](../scalar.md#explicit-dtype-conversion) applies to both destinations. Preserve each value exactly when possible. Round in-range values to nearest with ties to even when necessary. An out-of-range value or unsupported special value returns `Conversion`. There is no rounding option.

For a `Scalar<Real, F32>` named `x`, the following alternatives both return a `Scalar<Real, F64>`.

| Caller expression | Identity and ownership |
| --- | --- |
| `let y = (&x).result_in(NEW_OBJ).convert(F64)?.finish();` | Keep `x` unchanged. Give `y` independent identity. |
| `let x = x.result_in(SAME_OBJ).convert(F64)?.finish();` | Take ownership and bind the converted object again. On failure, return the input with the error. |

The consuming example uses `?` to propagate a failure. To keep the input, match the [failure](README.md#failure-information) before propagation. See [when conversion rounds](../../readme/result-in.md#when-does-conversion-round) for examples. Changing the number or meaning of components requires a separate interpretation.

For integer arithmetic, the affected method [returns an arithmetic error](README.md#failure-information) directly on overflow, division by zero or a nonintegral quotient. Never wrap, saturate or truncate a failed result. For floating-point operations, first enforce the [mathematical domain](../scalar.md#explicit-types-and-mathematical-domains), then apply the declared format's numerical rules to valid calculations. This includes checking for a zero divisor. See the [current implementation gaps](../implementation-plan.md#implementation-status). Arithmetic on an unsupported format or interpretation returns `Unsupported`. Compatible software emulation is automatic and preserves the requested computation type. Inspect the computation dtype and any emulation with [`operations()`](runtime.md#statistics). The target filtered report is `Report::OPERATIONS`.

## Standalone storage

Import `wishbone::storage::Storage` explicitly for the independent storage layer. [Ordinary calculation](imports.md#ordinary-calculations) needs no storage import.

`Storage` holds a known number of logical entries. Its public positions run from 1 through the length. A zero-length store has no valid position. It can be used directly without constructing a tensor.

Callers read, edit and iterate over logical entries. Only [internal components](../storage.md#storage-module-contract) can request physical buffers or specify storage strides.

| Operation | Arguments | Result and effect |
| --- | --- | --- |
| `new` | Length, initial contents | Owned storage. Choose `Fill` with a scalar, `Values` in order or `Exceptions` with a background and position–value pairs. |
| `describe` | — | Identity, scalar type, logical length, current storage category and occupied bytes |
| `read_entry` | Position | One scalar by value, including a background value where applicable |
| `write_entry` | Position, scalar | Replace one entry with exclusive access. Preserve the scalar type. |
| `fill` | Scalar | Replace all logical values with exclusive access. Preserve the length. |
| `iter` | — | Borrow storage for reading. Yield one wrapped scalar by value per logical position in ascending order. |
| `copy` | — | `NEW_OBJ` only. [Independent owned storage](README.md#ownership-and-independent-copies) with the same length, scalar type and logical values. |

Infer the domain and dtype from the typed inputs or the expected `Storage` type. For example, a fill with `Scalar<Real, F64>` determines both. An empty store with no other type information requires a declaration such as `Storage<Real, F64>`. Never infer either parameter from numerical magnitude, length or physical layout.

`Values` transfers a compatible collection of `Scalar` values. Its count must match the length. `Exceptions` requires unique, valid positions. All supplied values, including a background, must match the declared type. Empty contents are valid for length zero. No constructor makes uninitialized values readable.

### Logical iteration

Each item of `storage.iter()` has the same domain, dtype and component bits as a successful `read_entry` at that position. Include the background at every position without an exception. Empty storage yields no items. Neither iteration nor reading an entry requires a [calculation destination](README.md#where-a-result-goes).

For example, a store of length four with background 7 and an exception of 2 at position 3 yields the wrapped values $7,7,2,7$. The iterator can produce them directly from the compressed representation. It must not require a dense copy of the entire store. Use `write_entry` or `fill` for changes after releasing the borrow.

For an [independent copy](../../readme/result-in.md#borrowing-and-copying), use `(&storage).result_in(NEW_OBJ).copy()?.finish()`. Its entries can change independently of the source. Report a conflicting live borrow directly. For a memory shortage, apply the [runtime's waiting rules](runtime.md#waiting-for-memory).
