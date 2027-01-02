# Domain and dtype

[Wishbone](../../README.md) · [All memos](README.md)

A velocity component might be a real number stored in binary32. A Fourier amplitude might have real and imaginary components, each stored in binary32. The domain describes what the value means, and the dtype describes how **one component** is encoded.

`Scalar<Real, F32>` and `Scalar<Complex, F32>` share a dtype and have different domains. Ordinary arithmetic preserves the selected dtype. A conversion is an explicit calculation.

## Bring values into a model

Use `scalar!` for a literal, a configuration field or a value supplied by another library. The Rust type must match the named dtype exactly. For example, an `f32` value requires `F32` even if a wider representation would preserve it.

```rust
use wishbone::prelude::*;

fn main() -> Result<(), std::num::ParseFloatError> {
    let measured = "3.5";
    let x = scalar!(Real, F64, measured.parse::<f64>()?);
    let y = scalar!(Real, F64, 2.0);
    let z = Scalar::<Complex, F64>::new([x, y]);
    assert_eq!(z, scalar!(Complex, F64, 3.5, 2.0));

    let encoding = 0x3c00_u16;
    assert_eq!(scalar!(Real, F16, bits encoding), Scalar::multiplicative_identity());
    Ok(())
}
```

Parsing may fail, so `?` belongs on the parse call. Once Rust knows the exact type and number of components, construction returns the value directly. To consume a bit pattern, supply the exact unsigned word for the [encoding](../contracts/api/values.md#scalars). A random draw can still fail and uses `Scalar::new(Random(...))?`.

## Return an observation to the caller

Use `native()` when a real scalar has a matching Rust type. It returns that type directly and preserves the bits, including signed zero and floating-point NaN payloads. For a complex value, read the real and imaginary components in order. Neither operation needs runtime setup.

```rust
use wishbone::prelude::*;

fn main() {
    let seed = scalar!(Real, U64, 9_007_199_254_740_993_u64);
    let amplitude = scalar!(Complex, F32, -0.0, 0.25);
    let recorded_seed: u64 = seed.native();
    let parts: [f32; 2] = amplitude.components().map(|x| x.native());
    assert_eq!(recorded_seed, 9_007_199_254_740_993);
    assert_eq!(parts[0].to_bits(), (-0.0_f32).to_bits());
    assert_eq!(parts[1], 0.25);
}
```

Keep these types through the recording boundary. Passing the seed through `f64` loses its low bit. Passing an `f32` observation through an intermediate `f64` field can change its decimal representation. Check the bytes or values **after reading the recording back**. The output format determines which distinctions survive. Use [Wishbone snapshots](snapshots.md) when you need to restore the numerical object.

## Choose the precision before the operation

The values 120 and 20 both fit in a signed byte. Their sum does not. If the sum belongs in a wider dtype, widen the operands first.

```rust
use wishbone::{prelude::*, Result};

fn main() -> Result<()> {
    let a = scalar!(Real, I8, 120);
    let b = scalar!(Real, I8, 20);
    assert!((&a).result_in(NEW_OBJ).scalar_addition(&b).is_err());

    let wide = (&b).result_in(NEW_OBJ).convert(I64)?.finish();
    let sum = (&a).result_in(NEW_OBJ).convert(I64)?.scalar_addition(&wide)?.finish();
    assert_eq!(sum, scalar!(Real, I64, 140));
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
