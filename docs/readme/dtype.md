# Domain and dtype

[Wishbone](../../README.md) · [All memos](README.md)

A velocity component might be a real number stored in binary32. A Fourier amplitude might have real and imaginary components, each stored in binary32. The domain describes what the value means, and the dtype describes how **one component** is encoded.

`Scalar<Real, F32>` and `Scalar<Complex, F32>` share a dtype and have different domains. Ordinary arithmetic preserves the selected dtype. A conversion is an explicit calculation.

## Choose the precision before the operation

The values 120 and 20 both fit in a signed byte. Their sum does not. If the sum belongs in a wider dtype, widen the operands first.

```rust
use wishbone::{prelude::*, Result};

fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let a = scalar!(Real, I8, 120)?;
    let b = scalar!(Real, I8, 20)?;
    assert!((&a).result_in(NEW_OBJ).scalar_addition(&b).is_err());

    let wide = (&b).result_in(NEW_OBJ).convert(I64)?.finish();
    let sum = (&a).result_in(NEW_OBJ).convert(I64)?.scalar_addition(&wide)?.finish();
    assert_eq!(sum, scalar!(Real, I64, 140)?);
    Ok(())
}
```

Conversion preserves an exactly representable value. In-range values that require rounding use nearest with ties to even. An out-of-range conversion reports an error. Widening a previously rounded value cannot recover the discarded digits.

## Component dtypes

| Bits per component | Unsigned | Signed | Floating point |
| --- | --- | --- | --- |
| 8 | `U8` | `I8` | `F8E4M3FN`, `F8E5M2` |
| 16 | `U16` | `I16` | `F16`, `BF16` |
| 32 | `U32` | `I32` | `F32` |
| 64 | `U64` | `I64` | `F64` |
| 128 | `U128` | `I128` | `F128` |
| Pointer width | `Usize` | `Isize` | — |

Storage and bit construction support all listed encodings. Check arithmetic support per operation. In particular, `F8E4M3FN` and `F128` support conversion but lack general arithmetic kernels.

## Automatic software emulation

If an eligible software kernel can meet the required precision, Wishbone can select it automatically. A request with no compatible implementation returns an error. During a diagnostic run, set the logging threshold to `IMPORTANT` or `NORMAL` to identify emulated calculations. Include their recurring cost when comparing precisions.

[Conversion rules](../contracts/api/values.md#conversion-and-arithmetic) · [Conversion with the same identity](result-in.md#can-the-same-object-change-dtype)
