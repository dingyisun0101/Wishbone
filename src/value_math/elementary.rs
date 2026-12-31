//! Extra precision is private scratch space. A represented input is loaded
//! exactly. No arithmetic goes through f64 on the way to another encoding.
use super::*;
use num_bigint::Sign;
use rug::{Complex as C, Float, integer::Order, ops::Pow};

const PRECISION: u32 = 256;
fn load<T: DType>(v: T::Word) -> Result<Float> {
    let (mantissa, exponent) = exact::<T>(v)?;
    let n = i128::try_from(mantissa).map_err(|_| invalid(Reason::Overflow))?;
    let x = Float::with_val(PRECISION, n) << exponent;
    if n == 0 && T::bits(v) != 0 {
        Ok(-x)
    } else {
        Ok(x)
    }
}
fn round<T: DType>(value: &Float) -> Result<T::Word> {
    let sign = u128::from(value.is_sign_negative()) << (T::FORMAT.bits() - 1);
    if value.is_nan() {
        return Err(invalid(Reason::OutOfRange));
    }
    if value.is_zero() || value.get_exp().is_some_and(|e| e < -16500) {
        return Ok(T::decode(sign));
    }
    if value.is_infinite() || value.get_exp().is_some_and(|e| e > 16384) {
        let Format::Binary {
            exponent: e,
            fraction: f,
            finite_only: false,
        } = T::FORMAT
        else {
            return Err(invalid(Reason::Overflow));
        };
        return Ok(T::decode(sign | (((1u128 << e) - 1) << f)));
    }
    let (m, e) = value
        .to_integer_exp()
        .ok_or_else(|| invalid(Reason::OutOfRange))?;
    let sign = if value.is_sign_negative() {
        Sign::Minus
    } else {
        Sign::Plus
    };
    component::<T>(&BigInt::new(sign, m.to_digits::<u32>(Order::Lsf)), e)
}
pub(super) fn real<T: DType>(
    f: Function,
    a: T::Word,
    b: impl FnOnce() -> T::Word,
) -> Result<T::Word> {
    let x = load::<T>(a)?;
    let y = match f {
        Function::Sin => x.sin(),
        Function::Cos => x.cos(),
        Function::Exp => x.exp(),
        Function::Log if x > 0 => x.ln(),
        Function::Power => {
            let n = load::<T>(b())?;
            if x == 0 && n <= 0 || x < 0 && !n.is_integer() {
                return Err(invalid(Reason::OutOfRange));
            }
            x.pow(n)
        }
        _ => return Err(invalid(Reason::OutOfRange)),
    };
    round::<T>(&y)
}
pub(super) fn complex<D: Domain, T: DType>(
    f: Function,
    args: &[Scalar<D, T>],
) -> Result<Scalar<D, T>> {
    if !matches!(T::FORMAT, Format::Binary { .. }) {
        if f != Function::Power {
            return Err(unsupported::<T>());
        }
        let e = args[1].parts.as_ref();
        if e[1] != T::Word::default() {
            return Err(invalid(Reason::OutOfRange));
        }
        let mut count =
            u128::try_from(exact::<T>(e[0])?.0).map_err(|_| invalid(Reason::OutOfRange))?;
        if count == 0 && args[0].is_zero_value() {
            return Err(invalid(Reason::OutOfRange));
        }
        let mut x = args[0];
        let mut out = Scalar::one();
        while count != 0 {
            if count & 1 != 0 {
                out = out.binary(crate::dtype::Op::Multiply, x)?
            }
            count >>= 1;
            if count != 0 {
                x = x.binary(crate::dtype::Op::Multiply, x)?
            }
        }
        return Ok(out);
    }
    let input = |i: usize| -> Result<C> {
        let p = args[i].parts.as_ref();
        Ok(C::with_val(PRECISION, (load::<T>(p[0])?, load::<T>(p[1])?)))
    };
    let x = input(0)?;
    let z = match f {
        Function::Sin => x.sin(),
        Function::Cos => x.cos(),
        Function::Exp => x.exp(),
        Function::Log if !args[0].is_zero_value() => x.ln(),
        Function::Log => return Err(invalid(Reason::OutOfRange)),
        Function::Power => {
            let e = input(1)?;
            if args[0].is_zero_value() {
                if e.imag() != &0 || e.real() <= &0 {
                    return Err(invalid(Reason::OutOfRange));
                }
                return Ok(Scalar::zero());
            }
            x.pow(e)
        }
        _ => return Err(unsupported::<T>()),
    };
    let parts = [round::<T>(z.real())?, round::<T>(z.imag())?];
    Ok(Scalar {
        parts: D::array(|i| parts[i]),
    })
}
