//! Exact dyadic coordinates for periodicity, reflection and integer roots.
//! A common exponent avoids overflow and preserves parity across the full
//! range of component formats. Rounding occurs only at the result boundary.
use crate::{
    Calculation, Category, Complex, DType, Domain, Error, Format, Real, Reason, Result, ResultIn,
    Scalar,
    destination::{Independent, Output, Recovery, Slot, Transfer},
    encoding::{Magnitude, split},
    runtime::run,
};
use num_bigint::{BigInt, BigUint, Sign};
use std::cmp::Ordering;
mod elementary;
#[cfg(test)]
mod fp8;
#[cfg(test)]
mod intervals;

fn invalid(reason: Reason) -> Error {
    Error::new(
        "scalar_function",
        Category::Arithmetic,
        reason,
        "outside the function domain",
    )
}
fn unsupported<T: DType>() -> Error {
    Error::new(
        "scalar_function",
        Category::Unsupported,
        Reason::NoKernel,
        T::NAME,
    )
}
fn cpu<T: DType>() -> Result<()> {
    if crate::policy::selection().is_some_and(crate::Execution::required) {
        return Err(unsupported::<T>());
    }
    Ok(())
}
pub(crate) fn exact<T: DType>(word: T::Word) -> Result<(BigInt, i32)> {
    let (negative, m) = split(T::FORMAT, T::bits(word));
    let Magnitude::Finite(x, e) = m else {
        return Err(invalid(Reason::OutOfRange));
    };
    let n = BigInt::from(x);
    Ok((if negative { -n } else { n }, e))
}

pub(crate) fn component<T: DType>(n: &BigInt, exp: i32) -> Result<T::Word> {
    let sign = n.sign() == Sign::Minus;
    let x = n.magnitude();
    if x.bits() == 0 {
        return Ok(T::decode(0));
    }
    let overflow = || invalid(Reason::Overflow);
    let bits = match T::FORMAT {
        Format::Unsigned(w) | Format::Signed(w) => {
            debug_assert_eq!(exp, 0);
            let unsigned = matches!(T::FORMAT, Format::Unsigned(_));
            let limit = if unsigned {
                u128::MAX >> (128 - w)
            } else {
                (1u128 << (w - 1)) - u128::from(!sign)
            };
            let m = u128::try_from(x).map_err(|_| overflow())?;
            if m > limit || unsigned && sign {
                return Err(overflow());
            }
            if sign { m.wrapping_neg() } else { m }
        }
        Format::Binary {
            exponent: e,
            fraction: f,
            finite_only,
        } => {
            let bias = (1_i32 << (e - 1)) - 1;
            let leading = (exp + x.bits() as i32 - 1).max(1 - bias);
            let shift = leading - f as i32 - exp;
            let mantissa = if shift <= 0 {
                x << (-shift as usize)
            } else {
                let shift = shift as usize;
                let mut q = x >> shift;
                let r = x - (&q << shift);
                let mid = BigUint::from(1u8) << (shift - 1);
                if r > mid || r == mid && q.bit(0) {
                    q += 1u8;
                }
                q
            };
            let top = ((1u128 << e) - 1) << f;
            let raw = (((leading + bias - 1) as u128) << f)
                + u128::try_from(mantissa).map_err(|_| overflow())?;
            let max = if finite_only {
                top + (1u128 << f) - 2
            } else {
                top - 1
            };
            let magnitude = if raw > max {
                if finite_only {
                    return Err(overflow());
                }
                top
            } else {
                raw
            };
            (u128::from(sign) << (e + f)) | magnitude
        }
    };
    Ok(T::decode(bits))
}

pub(crate) fn compare<T: DType>(a: T::Word, b: T::Word) -> Result<Ordering> {
    match T::FORMAT {
        Format::Binary { .. } => crate::encoding::compare_float(T::FORMAT, T::bits(a), T::bits(b)),
        _ => a.partial_cmp(&b),
    }
    .ok_or_else(|| invalid(Reason::OutOfRange))
}

fn interval<T: DType>(
    x: T::Word,
    a: T::Word,
    b: T::Word,
    reflect: bool,
) -> Result<(T::Word, bool)> {
    // On [0,b] no subtraction of a large origin is needed. The remainder
    // of two finite binary floats is exactly representable in that format.
    // Reflect the absolute remainder so a tiny negative overshoot is never
    // rounded away by first adding the period. For a nonzero origin or an
    // overflowing period, retain the exact dyadic calculation.
    macro_rules! native {
        ($word:ty) => {{
            let value = <$word>::from_bits(T::bits(x) as _);
            let lo = <$word>::from_bits(T::bits(a) as _);
            let hi = <$word>::from_bits(T::bits(b) as _);
            if !value.is_finite() || !lo.is_finite() || !hi.is_finite() || lo >= hi {
                return Err(invalid(Reason::OutOfRange));
            }
            if value >= lo && (value < hi || reflect && value == hi) {
                return Ok((x, false));
            }
            if lo == 0. {
                let period = if reflect { hi + hi } else { hi };
                if period.is_finite() {
                    let r = value.abs() % period;
                    let odd = reflect
                        && if value < 0. {
                            r > 0. && r <= hi
                        } else {
                            r > hi || r == 0.
                        };
                    let mapped = if reflect && r > hi || !reflect && value < 0. {
                        period - r
                    } else {
                        r
                    };
                    let word = if mapped == 0. || !reflect && mapped == hi {
                        a
                    } else {
                        T::decode(u128::from(mapped.to_bits()))
                    };
                    return Ok((word, odd));
                }
            }
        }};
    }
    match T::NAME {
        "F32" => native!(f32),
        "F64" => native!(f64),
        _ => {}
    }
    interval_exact::<T>(x, a, b, reflect)
}

fn interval_exact<T: DType>(
    x: T::Word,
    a: T::Word,
    b: T::Word,
    reflect: bool,
) -> Result<(T::Word, bool)> {
    if !matches!(T::FORMAT, Format::Binary { .. }) {
        return Err(unsupported::<T>());
    }
    if compare::<T>(a, b)? != Ordering::Less {
        return Err(invalid(Reason::OutOfRange));
    }
    let (x0, px) = exact::<T>(x)?;
    let (a0, pa) = exact::<T>(a)?;
    let (b0, pb) = exact::<T>(b)?;
    let p = px.min(pa).min(pb);
    let value = x0 << ((px - p) as usize);
    let lo = a0 << ((pa - p) as usize);
    let hi = b0 << ((pb - p) as usize);
    if value >= lo && (value < hi || reflect && value == hi) {
        return Ok((x, false));
    }
    let length = &hi - &lo;
    let delta = &value - &lo;
    let period = if reflect {
        &length << 1usize
    } else {
        length.clone()
    };
    let mut r = &delta % &period;
    if r.sign() == Sign::Minus {
        r += &period;
    }
    // Count strict crossings. At an exact boundary the side approached
    // from inside the original interval determines the parity.
    let odd = reflect
        && (if value < lo {
            r >= length
        } else {
            r > length || r == BigInt::ZERO
        });
    if reflect && r > length {
        r = &period - r;
    }
    if r == BigInt::ZERO {
        return Ok((a, odd));
    }
    if r == length {
        return Ok((b, odd));
    }
    let result = component::<T>(&(lo + r), p)?;
    Ok((
        if !reflect && compare::<T>(result, b)?.is_eq() {
            a
        } else {
            result
        },
        odd,
    ))
}

/// One rounding, even when the exact radicand is too large for the result
/// format. Integer roots optionally require an exact perfect square.
fn root<T: DType>(n: &BigInt, exp: i32, floor: bool) -> Result<T::Word> {
    if n.sign() == Sign::Minus {
        return Err(invalid(Reason::OutOfRange));
    }
    if n == &BigInt::ZERO {
        return Ok(T::decode(0));
    }
    let m = n.magnitude();
    if let Format::Binary {
        exponent, fraction, ..
    } = T::FORMAT
    {
        if floor {
            return Err(unsupported::<T>());
        }
        let min = 2 - (1_i32 << (exponent - 1));
        let leading = (exp + m.bits() as i32 - 1).div_euclid(2).max(min);
        let unit = leading - fraction as i32;
        // Compare four times the exact squared length with (2q+1)^2.
        let shift = exp - 2 * unit;
        let scaled = if shift >= 0 {
            m << (shift as usize)
        } else {
            m >> ((-shift) as usize)
        };
        let mut q = scaled.sqrt();
        let midpoint = (&q << 1usize) + 1u8;
        let comparison = if shift >= 0 {
            (&scaled << 2usize).cmp(&midpoint.pow(2))
        } else {
            (m << 2usize).cmp(&(midpoint.pow(2) << ((-shift) as usize)))
        };
        if comparison.is_gt() || comparison.is_eq() && q.bit(0) {
            q += 1u8;
        }
        return component::<T>(&BigInt::from(q), unit);
    }
    let q = m.sqrt();
    if !floor && &q * &q != *m {
        return Err(invalid(Reason::NonIntegral));
    }
    component::<T>(&BigInt::from(q), 0)
}

fn sum_squares<T: DType>(x: T::Word, y: T::Word) -> Result<(BigInt, i32)> {
    let (a, pa) = exact::<T>(x)?;
    let (b, pb) = exact::<T>(y)?;
    let p = pa.min(pb);
    Ok((
        (a << ((pa - p) as usize)).pow(2) + (b << ((pb - p) as usize)).pow(2),
        p * 2,
    ))
}

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) enum Function {
    Magnitude,
    SquaredMagnitude,
    Root,
    IntegerRoot,
    Hypotenuse,
    Min,
    Max,
    Clamp,
    Periodic,
    Reflect,
    Floor,
    Ceiling,
    Round,
    NextUp,
    NextDown,
    Remainder,
    Power,
    Exp,
    Log,
    Sin,
    Cos,
}
impl Function {
    pub(crate) fn arity(self) -> usize {
        match self {
            Self::Min | Self::Max | Self::Hypotenuse | Self::Remainder | Self::Power => 2,
            Self::Clamp | Self::Periodic | Self::Reflect => 3,
            _ => 1,
        }
    }
    pub(crate) fn evaluate<D: Domain, T: DType>(
        self,
        values: &[Scalar<D, T>],
    ) -> Result<Scalar<D, T>> {
        let x = values[0].parts.as_ref()[0];
        let y = || values[1].parts.as_ref()[0];
        let z = || values[2].parts.as_ref()[0];
        if D::COUNT != 1 {
            return if self == Self::Root {
                complex_root(&values[0])
            } else {
                elementary::complex(self, values)
            };
        }
        let floating = matches!(T::FORMAT, Format::Binary { .. });
        let nonfinite = || invalid(Reason::OutOfRange);
        // Use the matching native width for common scalar functions. The
        // encoded formats take the exact path below, without a promotion.
        macro_rules! native {
            ($float:ty) => {{
                let a = <$float>::from_bits(T::bits(x) as _);
                let b = || <$float>::from_bits(T::bits(y()) as _);
                if !a.is_finite() || self.arity() == 2 && !b().is_finite() {
                    return Err(nonfinite());
                }
                let out = match self {
                    Self::Root if a >= 0.0 => a.sqrt(),
                    Self::Hypotenuse => a.hypot(b()),
                    Self::Floor => a.floor(),
                    Self::Ceiling => a.ceil(),
                    Self::Round => a.round_ties_even(),
                    Self::Exp => a.exp(),
                    Self::Log if a > 0.0 => a.ln(),
                    Self::Sin => a.sin(),
                    Self::Cos => a.cos(),
                    Self::Power if a == 0.0 && b() <= 0.0 => return Err(nonfinite()),
                    Self::Power if a < 0.0 && b().fract() != 0.0 => return Err(nonfinite()),
                    Self::Power => a.powf(b()),
                    _ => return Err(nonfinite()),
                };
                return Ok(Scalar {
                    parts: D::array(|_| T::decode(out.to_bits() as u128)),
                });
            }};
        }
        if T::NATIVE_FLOAT
            && matches!(
                self,
                Self::Root
                    | Self::Hypotenuse
                    | Self::Floor
                    | Self::Ceiling
                    | Self::Round
                    | Self::Exp
                    | Self::Log
                    | Self::Sin
                    | Self::Cos
                    | Self::Power
            )
        {
            match T::NAME {
                "F32" => native!(f32),
                "F64" => native!(f64),
                _ => unreachable!("native component type"),
            }
        }
        let value = match self {
            Self::Power if !floating => {
                let (negative, Magnitude::Finite(mut count, _)) = split(T::FORMAT, T::bits(y()))
                else {
                    unreachable!()
                };
                if values[0].is_zero_value() && (negative || count == 0) {
                    return Err(nonfinite());
                }
                let mut base = if negative {
                    T::apply(crate::dtype::Op::Divide, T::ONE, x)?
                } else {
                    x
                };
                let mut out = T::ONE;
                while count != 0 {
                    if count & 1 != 0 {
                        out = T::apply(crate::dtype::Op::Multiply, out, base)?;
                    }
                    count >>= 1;
                    if count != 0 {
                        base = T::apply(crate::dtype::Op::Multiply, base, base)?;
                    }
                }
                out
            }
            Self::Exp | Self::Log | Self::Sin | Self::Cos | Self::Power => {
                if !floating {
                    return Err(unsupported::<T>());
                }
                elementary::real::<T>(self, x, y)?
            }
            Self::Min => {
                if compare::<T>(x, y())?.is_gt() {
                    y()
                } else {
                    x
                }
            }
            Self::Max => {
                if compare::<T>(x, y())?.is_lt() {
                    y()
                } else {
                    x
                }
            }
            Self::Clamp => {
                if compare::<T>(y(), z())?.is_gt() {
                    return Err(nonfinite());
                }
                if compare::<T>(x, y())?.is_lt() {
                    y()
                } else if compare::<T>(x, z())?.is_gt() {
                    z()
                } else {
                    x
                }
            }
            Self::Periodic | Self::Reflect => interval::<T>(x, y(), z(), self == Self::Reflect)?.0,
            Self::Magnitude => {
                if !values[0].finite() {
                    return Err(nonfinite());
                }
                if floating {
                    T::decode(T::bits(x) & ((1u128 << (T::FORMAT.bits() - 1)) - 1))
                } else if x < T::Word::default() {
                    values[0].negated()?.parts.as_ref()[0]
                } else {
                    x
                }
            }
            Self::SquaredMagnitude => {
                if !values[0].finite() {
                    return Err(nonfinite());
                }
                if T::NATIVE_FLOAT || !floating {
                    T::apply(crate::dtype::Op::Multiply, x, x)?
                } else {
                    let (a, p) = exact::<T>(x)?;
                    component::<T>(&a.pow(2), 2 * p)?
                }
            }
            Self::IntegerRoot | Self::Root => {
                if self == Self::IntegerRoot && floating {
                    return Err(unsupported::<T>());
                }
                if values[0].is_zero_value() {
                    x
                } else {
                    let (m, p) = exact::<T>(x)?;
                    root::<T>(&m, p, self == Self::IntegerRoot)?
                }
            }
            Self::Hypotenuse => {
                let (m, p) = sum_squares::<T>(x, y())?;
                root::<T>(&m, p, false)?
            }
            Self::Remainder => {
                let (a, pa) = exact::<T>(x)?;
                let (b, pb) = exact::<T>(y())?;
                if b == BigInt::ZERO {
                    return Err(invalid(Reason::DivisionByZero));
                }
                let p = pa.min(pb);
                let modulus = BigInt::from(b.magnitude() << ((pb - p) as usize));
                let mut r = (a << ((pa - p) as usize)) % &modulus;
                if r.sign() == Sign::Minus {
                    r += &modulus;
                }
                component::<T>(&r, p)?
            }
            Self::Floor | Self::Ceiling | Self::Round => {
                if !floating {
                    return Err(unsupported::<T>());
                }
                let (a, p) = exact::<T>(x)?;
                if p >= 0 || a == BigInt::ZERO {
                    return Ok(values[0]);
                }
                let shift = (-p) as usize;
                let mut q = a.magnitude() >> shift;
                let r = a.magnitude() - (&q << shift);
                let mid = BigUint::from(1u8) << (shift - 1);
                let neg = a.sign() == Sign::Minus;
                if r != BigUint::ZERO
                    && match self {
                        Self::Floor => neg,
                        Self::Ceiling => !neg,
                        _ => r > mid || r == mid && q.bit(0),
                    }
                {
                    q += 1u8;
                }
                let val = component::<T>(&BigInt::from(q), 0)?;
                if neg {
                    T::decode(T::bits(val) | (1u128 << (T::FORMAT.bits() - 1)))
                } else {
                    val
                }
            }
            Self::NextUp | Self::NextDown => {
                if !floating {
                    return Err(unsupported::<T>());
                }
                let bits = T::bits(x);
                let sign = 1u128 << (T::FORMAT.bits() - 1);
                let down = self == Self::NextDown;
                let (neg, mag) = split(T::FORMAT, bits);
                match mag {
                    Magnitude::Nan => return Err(nonfinite()),
                    Magnitude::Infinity if neg == down => x,
                    Magnitude::Finite(0, _) => T::decode(if down { sign | 1 } else { 1 }),
                    _ => {
                        let bits = if down == neg { bits + 1 } else { bits - 1 };
                        if matches!(split(T::FORMAT, bits).1, Magnitude::Nan) {
                            return Err(invalid(Reason::Overflow));
                        }
                        T::decode(bits)
                    }
                }
            }
        };
        Ok(Scalar {
            parts: D::array(|_| value),
        })
    }
}

/// Resolve the sign and the final rounding of both principal components.
/// The integer grid is fine enough that every output midpoint squared is
/// an integer. A sticky bit distinguishes an exact tie from a remainder.
fn complex_root<D: Domain, T: DType>(input: &Scalar<D, T>) -> Result<Scalar<D, T>> {
    let parts = input.parts.as_ref();
    let (a, pa) = exact::<T>(parts[0])?;
    let (b, pb) = exact::<T>(parts[1])?;
    let neg = b.sign() == Sign::Minus || b == BigInt::ZERO && split(T::FORMAT, T::bits(parts[1])).0;
    let floating = matches!(T::FORMAT, Format::Binary { .. });
    let unit = match T::FORMAT {
        Format::Binary {
            exponent, fraction, ..
        } => 1 - (1i32 << (exponent - 1)) - fraction as i32,
        _ => 0,
    };
    let a = a << ((pa - 2 * unit) as usize);
    let b = b << ((pb - 2 * unit) as usize);
    let sum = a.pow(2) + b.pow(2);
    let h = sum.sqrt();
    let exact_length = &h * &h == sum;
    let component_root = |double: BigInt, negative: bool| -> Result<T::Word> {
        let q = (&double >> 1usize).sqrt();
        let exact = exact_length && (q.pow(2) << 1usize) == double;
        let value = if floating {
            component::<T>(&((q << 1usize) + u8::from(!exact)), unit - 1)?
        } else {
            if !exact {
                return Err(invalid(Reason::NonIntegral));
            }
            return component::<T>(&if negative { -q } else { q }, 0);
        };
        Ok(if negative {
            T::decode(T::bits(value) | (1u128 << (T::FORMAT.bits() - 1)))
        } else {
            value
        })
    };
    let re = component_root(&h + &a, false)?;
    let im = component_root(h - a, neg)?;
    Ok(Scalar {
        parts: D::array(|i| if i == 0 { re } else { im }),
    })
}

impl<D: Domain, T: DType> Scalar<D, T> {
    /// True when every component is finite, independent of storage.
    pub fn is_finite(&self) -> bool {
        self.finite()
    }
}

impl<T: DType> Scalar<Real, T> {
    /// Parity of the number of strict boundary crossings in unfolded coordinates.
    pub fn has_odd_reflection_count(&self, a: &Self, b: &Self) -> Result<bool> {
        run("has_odd_reflection_count", None, T::NAME, 1, || {
            cpu::<T>()?;
            Ok(interval::<T>(self.parts[0], a.parts[0], b.parts[0], true)?.1)
        })
    }
}

type Next<D, T, S> = Calculation<Scalar<D, T>, <S as Slot<Scalar<D, T>>>::Next>;

macro_rules! functions {
    ([$($generic:ident : $bound:ident),*] $domain:ident; $($(#[$doc:meta])* $name:ident($($arg:ident),*) => $function:ident;)*) => {
        impl<$($generic:$bound,)* T:DType,S:Slot<Scalar<$domain,T>>> Calculation<Scalar<$domain,T>,S> {
            $($(#[$doc])*
            pub fn $name(self,$($arg:&Scalar<$domain,T>),*)->Result<Next<$domain,T,S>>{
                let name=stringify!($name);
                self.step(name,|x|run(name,None,T::NAME,1,||{
                    let values=[*x,$(*$arg),*];
                    #[cfg(feature="cuda")]
                    if crate::accelerator::required(){
                        return crate::accelerator::scalar_function(Function::$function,&values);
                    }
                    Function::$function.evaluate(&values)
                }))
            })*
        }
        impl<$($generic:$bound,)* T:DType> Calculation<Scalar<$domain,T>,Transfer<Scalar<$domain,T>>> {
            $($(#[$doc])*
            pub fn $name(self,$($arg:&Scalar<$domain,T>),*)->Recovery<Scalar<$domain,T>,Scalar<$domain,T>>{
                self.update_owner(stringify!($name),|x|{
                    x.result_in(crate::SAME_OBJ).$name($($arg),*)?.finish();
                    Ok(())
                })
            })*
        }
        impl<$($generic:$bound,)* T:DType,const N:usize> crate::Expression<$domain,T,N>{
            $($(#[$doc])*
            pub fn $name(&self,$($arg:impl Into<Self>),*)->Self{
                let mut result=self.clone();
                $(result.0.extend($arg.into().0);)*
                result.0.push(crate::local::Step::Function(Function::$function));
                result
            })*
        }
    }
}
functions!([D:Domain] D;
    /// Nonnegative real or principal complex square root. Integer results must be exact.
    square_root()=>Root;
    /// Raise to a same-typed exponent. Zero requires a strictly positive exponent.
    power(exponent)=>Power;
    /// Natural exponential.
    exponential()=>Exp;
    /// Natural logarithm, using the principal branch for complex inputs.
    natural_logarithm()=>Log;
    /// Sine in radians.
    sine()=>Sin;
    /// Cosine in radians.
    cosine()=>Cos;
);
functions!([] Real;
    /// Absolute value in the declared dtype.
    magnitude()=>Magnitude;
    /// Square of the magnitude without an intermediate square root.
    squared_magnitude()=>SquaredMagnitude;
    /// Floor of the square root of a nonnegative integer.
    integer_square_root()=>IntegerRoot;
    /// Length of the two-component vector with the given coordinates.
    hypotenuse(y)=>Hypotenuse;
    /// Lesser value. A tie preserves the first operand.
    minimum(y)=>Min;
    /// Greater value. A tie preserves the first operand.
    maximum(y)=>Max;
    /// Restrict the coordinate to the closed interval.
    clamp(lower,upper)=>Clamp;
    /// Representative in the half-open interval, rounded once.
    periodic_representative(lower,upper)=>Periodic;
    /// Mirror into the closed interval with strict endpoint crossings.
    reflection_into_interval(lower,upper)=>Reflect;
    /// Greatest integer no larger than the argument, in the same floating format.
    floor()=>Floor;
    /// Least integer no smaller than the argument, in the same floating format.
    ceiling()=>Ceiling;
    /// Nearest integer with ties to even, in the same floating format.
    round()=>Round;
    /// Next representable value towards positive infinity.
    next_up()=>NextUp;
    /// Next representable value towards negative infinity.
    next_down()=>NextDown;
    /// Nonnegative remainder with respect to the magnitude of a nonzero modulus.
    euclidean_remainder(modulus)=>Remainder;
);

pub(crate) fn modulus<T: DType>(x: Scalar<Complex, T>, squared: bool) -> Result<Scalar<Real, T>> {
    let [a, b] = x.parts;
    let (n, p) = sum_squares::<T>(a, b)?;
    let word = if squared {
        component::<T>(&n, p)?
    } else {
        root::<T>(&n, p, false)?
    };
    Ok(Scalar { parts: [word] })
}
impl<T: DType, S: Independent<Scalar<Complex, T>>> Calculation<Scalar<Complex, T>, S> {
    fn length(self, name: &'static str, squared: bool) -> Result<Output<Scalar<Real, T>>> {
        let _placement = self.enter(name)?;
        run(name, None, T::NAME, 1, || {
            cpu::<T>()?;
            modulus(*self.slot.get(), squared).map(Output::ready)
        })
    }
    /// Real modulus. A change of domain requires an independent destination.
    pub fn magnitude(self) -> Result<Output<Scalar<Real, T>>> {
        self.length("magnitude", false)
    }
    /// Squared real modulus without intermediate rounding.
    pub fn squared_magnitude(self) -> Result<Output<Scalar<Real, T>>> {
        self.length("squared_magnitude", true)
    }
}
