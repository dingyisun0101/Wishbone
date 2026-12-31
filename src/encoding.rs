//! Component formats and explicit, single-rounding conversions.
//! A finite source is represented exactly by a sign, integer significand and power of two.
use crate::{Category, Error, Reason, Result};

/// One mathematical component's encoding.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Format {
    /// Unsigned integer width.
    Unsigned(u32),
    /// Two's-complement integer width.
    Signed(u32),
    /// Binary floating point. E4M3FN reserves only the last fraction for NaN.
    Binary {
        /// Exponent field width.
        exponent: u32,
        /// Explicit fraction field width.
        fraction: u32,
        /// Whether infinity is absent.
        finite_only: bool,
    },
}
impl Format {
    /// Number of bits occupied by one component.
    pub const fn bits(self) -> u32 {
        match self {
            Self::Unsigned(n) | Self::Signed(n) => n,
            Self::Binary {
                exponent, fraction, ..
            } => 1 + exponent + fraction,
        }
    }
}
#[derive(Clone, Copy)]
pub(crate) enum Magnitude {
    Finite(u128, i32),
    Infinity,
    Nan,
}
fn mask(bits: u32) -> u128 {
    u128::MAX >> (128 - bits)
}
pub(crate) fn split(format: Format, bits: u128) -> (bool, Magnitude) {
    use Magnitude::*;
    let negative = bits >> (format.bits() - 1) != 0;
    match format {
        Format::Unsigned(_) => (false, Finite(bits, 0)),
        Format::Signed(n) => (
            negative,
            Finite(
                if negative {
                    bits.wrapping_neg() & mask(n)
                } else {
                    bits
                },
                0,
            ),
        ),
        Format::Binary {
            exponent: e,
            fraction: f,
            finite_only,
        } => {
            let exp = (bits >> f) & mask(e);
            let frac = bits & mask(f);
            let bias = (1i32 << (e - 1)) - 1;
            let value = if exp == mask(e) && (!finite_only || frac == mask(f)) {
                if frac == 0 { Infinity } else { Nan }
            } else {
                Finite(
                    frac | (u128::from(exp != 0) << f),
                    exp.max(1) as i32 - bias - f as i32,
                )
            };
            (negative, value)
        }
    }
}
/// Compare binary encodings without a conversion through a smaller machine dtype.
pub(crate) fn compare_float(format: Format, a: u128, b: u128) -> Option<std::cmp::Ordering> {
    let (_, x) = split(format, a);
    let (_, y) = split(format, b);
    if matches!(x, Magnitude::Nan) || matches!(y, Magnitude::Nan) {
        return None;
    }
    if matches!((x, y), (Magnitude::Finite(0, _), Magnitude::Finite(0, _))) {
        return Some(std::cmp::Ordering::Equal);
    }
    let sign = 1u128 << (format.bits() - 1);
    let key = |bits: u128| {
        if bits & sign == 0 {
            bits | sign
        } else {
            (!bits) & (sign - 1)
        }
    };
    Some(key(a).cmp(&key(b)))
}
/// Compare magnitudes exactly before rounding. Aligned significands fit in 128 bits.
fn above(x: u128, p: i32, y: u128, q: i32) -> bool {
    let a = 127 - x.leading_zeros() as i32 + p;
    let b = 127 - y.leading_zeros() as i32 + q;
    a > b || (a == b && (x << x.leading_zeros()) > (y << y.leading_zeros()))
}
/// Round x * 2^p to the nearest integer, using the retained low bit on a tie.
fn round(x: u128, p: i32) -> u128 {
    if p >= 0 {
        return x << p;
    }
    let n = (-p) as u32;
    if n > 128 {
        return 0;
    }
    let quotient = x.checked_shr(n).unwrap_or(0);
    let tail = x & mask(n);
    let half = 1 << (n - 1);
    quotient + u128::from(tail > half || tail == half && quotient & 1 != 0)
}
/// Convert the represented value. No intermediate floating point can lose precision.
pub(crate) fn convert(bits: u128, source: Format, target: Format) -> Result<u128> {
    use Magnitude::*;
    if source == target {
        return Ok(bits);
    }
    let fail = || {
        Error::new(
            "convert",
            Category::Conversion,
            Reason::OutOfRange,
            format!("{source:?} to {target:?}"),
        )
    };
    let (negative, magnitude) = split(source, bits);
    let sign = u128::from(negative) << (target.bits() - 1);
    match target {
        Format::Unsigned(n) | Format::Signed(n) => {
            let Finite(x, p) = magnitude else {
                return Err(fail());
            };
            if x == 0 {
                return Ok(0);
            }
            let max = match target {
                Format::Unsigned(_) if negative => return Err(fail()),
                Format::Unsigned(_) => mask(n),
                _ if negative => 1 << (n - 1),
                _ => mask(n - 1),
            };
            if above(x, p, max, 0) {
                return Err(fail());
            }
            let value = round(x, p);
            Ok(if negative {
                value.wrapping_neg() & mask(n)
            } else {
                value
            })
        }
        Format::Binary {
            exponent: e,
            fraction: f,
            finite_only,
        } => {
            let top = mask(e) << f;
            let (x, p) = match magnitude {
                Finite(0, _) => return Ok(sign),
                Finite(x, p) => (x, p),
                Infinity if finite_only => return Err(fail()),
                Infinity => return Ok(sign | top),
                Nan => return Ok(sign | top | if finite_only { mask(f) } else { 1 << (f - 1) }),
            };
            let bias = (1i32 << (e - 1)) - 1;
            let max_exp = mask(e) as i32 - i32::from(!finite_only) - bias;
            if above(
                x,
                p,
                mask(f + 1) - u128::from(finite_only),
                max_exp - f as i32,
            ) {
                return Err(fail());
            }
            let exponent = (127 - x.leading_zeros() as i32 + p).max(1 - bias);
            let significand = round(x, p + f as i32 - exponent);
            // Including the implicit leading bit handles subnormals and carries into the exponent.
            Ok(sign | ((((exponent + bias - 1) as u128) << f) + significand))
        }
    }
}
