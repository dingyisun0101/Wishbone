# Scalar contract

Scalar defines how to interpret one numerical entry and what an operation on it must produce. The [public value API](api/values.md#scalars) defines what the caller writes. The [module boundaries](architecture.md) keep physical layout, backend selection and execution outside these rules.

## One entry

**`ValueType` is internal.** Derive it from the [domain and dtype](api/README.md#domain-and-dtype) of the scalar or collection, including when that collection is empty. On restore, reconstruct it from verified metadata and compare it with the requested object type. Callers never build, pass or synchronize this description. The contract requires no separate runtime object when the type already supplies the information.

| Description | Defines | Example |
| --- | --- | --- |
| `Domain` | Mathematical meaning and arithmetic rules | `Complex` |
| `DType` | Exact [encoding](../../README.md#component-dtypes) of one component | `F32` |
| `ValueType` | Derived description of the domain, encoding and ordered components | Two binary32 components in real and imaginary order for a Cartesian complex value |
| `Scalar<Complex, F32>` | One value of that type, preserving its ordered component bits | The value $3+4i$ |

The same pair of component values $(3,4)$ can have different meanings. In the `Complex` domain, multiplying $3+4i$ by $1+2i$ gives $-5+10i$. An uninterpreted pair has an order and an encoding. Those facts alone define no multiplication. Reject a request for an undefined product. Neither the number of components nor their placement in memory can select an algebra.

For a homogeneous collection, resolve the value type once for the collection. A tensor of one million complex values has one million entries and two million components. Interleaving the components or separating them into two buffers preserves that type. A backend can work directly on the buffers. No per-entry runtime type tag, allocation or public method call is required.

## Operation boundary

1. **Validate meaning.** Given an operation and the operand value types, check the required type relationships and whether the operation is defined. Determine the result type, arithmetic rules and possible failures independently of available hardware. For a reduction, specify any required identity or ordering. An empty sum needs a defined additive identity. Cartesian complex values have no implicit ordering for a minimum.
2. **Select execution.** The planner matches these requirements and the active numerical policy against kernel capabilities. Follow [automatic emulation](../../README.md#automatic-software-emulation) at the requested precision. A type can support storage and exact copying even when no kernel supports the requested operation.
3. **Execute and report.** Apply the same rules to a standalone operation and to every participating entry of a bulk operation. Check data-dependent failures during execution. The calling layer adds the logical position when known and enforces the [destination and failure rules](api/README.md#where-a-result-goes). A failed step cannot expose a partial update.

Ordinary arithmetic requires matching domains and dtypes. Enforce equality through the public static types. When a backend receives runtime type information, check compatibility before dispatch. Every arithmetic step preserves the declared dtype. Copying, changing layout and lossless serialization preserve both parameters and all component bits, including signed zeros and NaN payloads.

Each mathematical method completes its own rounding and error checks. In the chain `(&x).result_in(NEW_OBJ).scalar_multiplication(&y)?.scalar_addition(&z)?.finish()`, the addition receives the product rounded to the declared dtype. The same rule applies to bulk calls. Within one method, the backend may use any arithmetic strategy that meets that operation's numerical contract, including [fused multiply-add in contractions](tensor-arithmetic.md#rounding-in-contractions).

The [proposed scalar functions](api/scalar-functions.md) extend the mathematical vocabulary. Their numerical policies are under review.

## Explicit dtype conversion

The caller [supplies only the target dtype](api/values.md#conversion-and-arithmetic). Preserve the domain and component roles. The [destination](api/README.md#where-a-result-goes) determines whether the object retains its identity. Apply the following rule to each current component value.

1. Preserve the value exactly whenever the target can represent it. A conversion can succeed even if some other values of the source dtype would fail.
2. For a finite value within the target's range that falls between two representable values, choose the nearer one. Break a tie by choosing the even integer or the floating-point value whose significand ends in a zero bit. Round directly from the source value to the target precision.
3. Report `Conversion` for a finite value outside the target's range or a special value the target cannot represent, such as infinity for an integer target. Check range before rounding. Never clamp or wrap.

These rules specify the result. A backend can use a single operation when it produces that result. A conversion that requires rounding succeeds. A failed component prevents any partial update to the scalar or tensor.

## Checks for alternative implementations

| Request | Expected outcome |
| --- | --- |
| Add `Scalar<Real, F16>` and `Scalar<Real, BF16>` | Reject the dtype mismatch. Equal widths do not authorize conversion. |
| Add `Scalar<Real, F64>` and `Scalar<Complex, F64>` with zero imaginary part | Reject the domain mismatch. The component values cannot trigger a conversion. |
| Convert the component dtype of $3+4i$ from `F64` to `F32` | Return `Scalar<Complex, F32>` with both components preserved exactly. |
| Convert `I32` values 16,777,216, 16,777,217 and 16,777,219 to `F32` | All succeed. The first is exact. The two ties round to 16,777,216 and 16,777,220 respectively. |
| Convert `F64` values 2.5, 3.5 and −2.5 to `I32` | Return 2, 4 and −2 respectively. |
| Convert the `F64` tensor $(1.25,256)$ to `U8` | Entry 2 fails with `Conversion`. With `SAME_OBJ`, recover the unchanged tensor with the error. With `NEW_OBJ`, the source stays unchanged and no result is returned. |
| Multiply $3+4i$ by $1+2i$ using interleaved and separate component buffers | Both give $-5+10i$. Repeating the request on two uninterpreted pairs gives `Unsupported`. |
| Starting at signed 8-bit 120, add 5 and then 3 in one `SAME_OBJ` chain | The second addition reports `Arithmetic`. The receiver remains 125. |
| Add $(1,1)$ to a tensor containing signed 8-bit entries $(1,127)$ using `SAME_OBJ` | Overflow at the second entry fails the whole addition. The tensor remains $(1,127)$. |
| Convert signed 16-bit 256 to unsigned 8-bit | `Conversion`. The source remains 256. |
| Copy a `Scalar<Real, F128>` when multiplication is unavailable | The copy preserves all bits. Multiplication needs a compatible native or emulated kernel, otherwise it reports `Unsupported`. |

These checks describe required outcomes. Kernel signatures, concrete Rust representations and allocation strategies remain open.
