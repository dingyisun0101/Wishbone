# Scalar contract

**Internal review draft.** Scalar defines how to interpret one numerical entry and what an operation on it must produce. The [public value API](api/values.md#scalars) defines what the caller writes. The [module boundaries](architecture.md) keep physical layout, backend selection and execution outside these rules.

## One entry

**`ValueType` is internal.** Derive it from the typed scalar or collection, including when that collection is empty. On restore, reconstruct it from verified metadata and compare it with the requested object type. Callers never build, pass or synchronize this description. The contract requires no separate runtime object when the type already supplies the information.

| Description | Defines | Example |
| --- | --- | --- |
| `DType` | Exact [encoding](../README.md#component-dtypes) of one component | `F32` |
| `ValueType` | One component encoding, the interpretation and its component count | `F32` with `CartesianComplex`, two components in real and imaginary order |
| `Scalar` | One value of that type, preserving its ordered component bits | The value $3+4i$ |

The same pair of component values $(3,4)$ can have different meanings. With `CartesianComplex`, multiplying by $(1,2)$ gives $-5+10i$. With `Components(2)`, the pair has an order and an encoding. Those facts alone define no multiplication. Reject a request for an undefined product. The caller must explicitly supply the intended interpretation. Neither the number of components nor their placement in memory can select an algebra.

For a homogeneous collection, resolve the value type once for the collection. A tensor of one million complex values has one million entries and two million components. Interleaving the components or separating them into two buffers preserves that type. A backend can work directly on the buffers. No per-entry runtime type tag, allocation or public method call is required.

## Operation boundary

1. **Validate meaning.** Given an operation and the operand value types, check the required type relationships and whether the operation is defined. Determine the result type, arithmetic rules and possible failures independently of available hardware. For a reduction, specify any required identity or ordering. An empty sum needs a defined additive identity. Cartesian complex values have no implicit ordering for a minimum.
2. **Select execution.** The planner matches these requirements and the active numerical policy against kernel capabilities. Follow [automatic emulation](../README.md#automatic-software-emulation) at the requested precision. A type can support storage and exact copying even when no kernel supports the requested operation.
3. **Execute and report.** Apply the same rules to a standalone operation and to every participating entry of a bulk operation. Check data-dependent failures during execution. The calling layer adds the logical position when known and enforces the [destination and failure rules](api/README.md#where-a-result-goes). A failed step cannot expose a partial update.

Ordinary arithmetic requires matching value types. An [explicit conversion](api/values.md#conversion-and-arithmetic) supplies the target encoding and conversion rule and preserves the component interpretation. Copying, changing layout and lossless serialization preserve all component bits, including signed zeros and NaN payloads. Converting the encoding and changing the interpretation are separate operations.

## Checks for alternative implementations

| Request | Expected outcome |
| --- | --- |
| Add `F16` and `BF16` single values | `Type`. Equal widths do not authorize conversion. |
| Multiply the two complex values above using interleaved and separate component buffers | Both give $-5+10i$. Repeating the request on two uninterpreted pairs gives `Unsupported`. |
| Starting at signed 8-bit 120, add 5 and then 3 in one Self chain | The second addition reports `Arithmetic`. The receiver remains 125. |
| Add $(1,1)$ to a tensor containing signed 8-bit entries $(1,127)$ using Self | Overflow at the second entry fails the whole addition. The tensor remains $(1,127)$. |
| Convert signed 16-bit 256 to unsigned 8-bit with `Exact` | `Conversion`. The source remains 256. |
| Copy an `F128` value when multiplication is unavailable | The copy preserves all bits. Multiplication needs a compatible native or emulated kernel, otherwise it reports `Unsupported`. |

These checks describe required outcomes. Kernel signatures, concrete Rust representations and allocation strategies remain open.
