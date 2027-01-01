//! Typed numerical entries. The same component kernels serve standalone and bulk operations.
use crate::{
    Calculation, Category, DType, Error, Reason, Result, ResultIn,
    destination::{Independent, Output, Recovery, SameObject, Slot, Transfer},
    dtype::Op,
    encoding::convert,
    runtime::run,
};
use std::fmt::Debug;

/// Mathematical real values, with one component per entry.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Real;
/// Cartesian complex values, with real component followed by imaginary component.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub struct Complex;
mod sealed {
    pub trait Domain {}
    impl Domain for super::Real {}
    impl Domain for super::Complex {}
}
/// Meaning and fixed component count of an entry.
pub trait Domain:
    sealed::Domain + Debug + Clone + Copy + PartialEq + Send + Sync + 'static
{
    /// Statically sized component array with no per-entry discriminant.
    type Parts<T: Copy + Debug + PartialEq + Send + Sync + zerocopy::IntoBytes + zerocopy::Immutable + zerocopy::FromBytes>: AsRef<[T]>
        + AsMut<[T]>
        + Copy
        + Debug
        + PartialEq
        + Send
        + Sync + zerocopy::IntoBytes + zerocopy::Immutable + zerocopy::FromBytes;
    /// Construct an ordered component array of this domain's length.
    fn array<
        T: Copy
            + Debug
            + PartialEq
            + Send
            + Sync
            + zerocopy::IntoBytes
            + zerocopy::Immutable
            + zerocopy::FromBytes,
    >(
        f: impl FnMut(usize) -> T,
    ) -> Self::Parts<T>;
    /// Number of components in an entry.
    const COUNT: usize;
}
impl Domain for Real {
    type Parts<
        T: Copy
            + Debug
            + PartialEq
            + Send
            + Sync
            + zerocopy::IntoBytes
            + zerocopy::Immutable
            + zerocopy::FromBytes,
    > = [T; 1];
    fn array<
        T: Copy
            + Debug
            + PartialEq
            + Send
            + Sync
            + zerocopy::IntoBytes
            + zerocopy::Immutable
            + zerocopy::FromBytes,
    >(
        f: impl FnMut(usize) -> T,
    ) -> Self::Parts<T> {
        std::array::from_fn(f)
    }
    const COUNT: usize = 1;
}
impl Domain for Complex {
    type Parts<
        T: Copy
            + Debug
            + PartialEq
            + Send
            + Sync
            + zerocopy::IntoBytes
            + zerocopy::Immutable
            + zerocopy::FromBytes,
    > = [T; 2];
    fn array<
        T: Copy
            + Debug
            + PartialEq
            + Send
            + Sync
            + zerocopy::IntoBytes
            + zerocopy::Immutable
            + zerocopy::FromBytes,
    >(
        f: impl FnMut(usize) -> T,
    ) -> Self::Parts<T> {
        std::array::from_fn(f)
    }
    const COUNT: usize = 2;
}

/// A value with static domain and component encoding. Arithmetic requires a destination.
#[repr(transparent)]
#[derive(Debug, Clone, Copy, zerocopy::IntoBytes, zerocopy::Immutable, zerocopy::FromBytes)]
pub struct Scalar<D: Domain, T: DType> {
    pub(crate) parts: D::Parts<T::Word>,
}
impl<D: Domain, T: DType> PartialEq for Scalar<D, T> {
    fn eq(&self, other: &Self) -> bool {
        if matches!(T::FORMAT, crate::Format::Binary { .. }) && !matches!(T::NAME, "F32" | "F64") {
            return self.bits().zip(other.bits()).all(|(a, b)| {
                crate::encoding::compare_float(T::FORMAT, a, b) == Some(std::cmp::Ordering::Equal)
            });
        }
        self.parts == other.parts
    }
}
impl<D: Domain, T: DType> Scalar<D, T> {
    /// Assemble wrapped components in mathematical order, or sample one scalar.
    pub fn new(parts: impl crate::random::ScalarInput<D, T>) -> Result<Self> {
        run("scalar.new", None, T::NAME, 1, || parts.build())
    }
    /// Ordered real components with the original bits.
    pub fn components(&self) -> D::Parts<Scalar<Real, T>> {
        D::array(|i| Scalar {
            parts: [self.parts.as_ref()[i]],
        })
    }
    #[doc(hidden)]
    pub fn __literal(parts: D::Parts<T::Word>) -> Result<Self>
    where
        T: NativeLiteral,
    {
        crate::Runtime::active().map_err(|e| e.during("scalar"))?;
        Ok(Self { parts })
    }
    #[doc(hidden)]
    pub fn __bits(parts: D::Parts<u128>) -> Result<Self> {
        crate::Runtime::active().map_err(|e| e.during("scalar"))?;
        let mut s = Self::zero();
        for (out, &bits) in s.parts.as_mut().iter_mut().zip(parts.as_ref()) {
            if bits.checked_shr(T::FORMAT.bits()).unwrap_or(0) != 0 {
                return Err(Error::new(
                    "scalar",
                    Category::Conversion,
                    Reason::OutOfRange,
                    T::NAME,
                ));
            }
            *out = T::decode(bits);
        }
        Ok(s)
    }
    /// Additive identity in the declared domain and dtype.
    pub fn additive_identity() -> Self {
        Self::zero()
    }
    /// Multiplicative identity in the declared domain and dtype.
    pub fn multiplicative_identity() -> Self {
        Self::one()
    }
    pub(crate) fn zero() -> Self {
        Self {
            parts: D::array(|_| T::Word::default()),
        }
    }
    pub(crate) fn one() -> Self {
        let mut s = Self::zero();
        s.parts.as_mut()[0] = T::ONE;
        s
    }
    pub(crate) fn bits(&self) -> impl Iterator<Item = u128> + '_ {
        self.parts.as_ref().iter().copied().map(T::bits)
    }
    pub(crate) fn finite(&self) -> bool {
        let crate::Format::Binary {
            exponent,
            fraction,
            finite_only,
        } = T::FORMAT
        else {
            return true;
        };
        // E4M3FN reserves just the last significand. For IEEE formats
        // every all-ones exponent denotes an infinity or NaN.
        let mask = if finite_only {
            (1u128 << (exponent + fraction)) - 1
        } else {
            ((1u128 << exponent) - 1) << fraction
        };
        self.bits().all(|part| part & mask != mask)
    }
    fn change_sign(mut self, start: usize) -> Result<Self> {
        for x in &mut self.parts.as_mut()[start..] {
            *x = if matches!(T::FORMAT, crate::Format::Binary { .. }) {
                T::decode(T::bits(*x) ^ (1u128 << (T::FORMAT.bits() - 1)))
            } else {
                T::apply(Op::Subtract, T::Word::default(), *x)?
            };
        }
        Ok(self)
    }
    pub(crate) fn conjugate(self) -> Result<Self> {
        self.change_sign(1)
    }
    pub(crate) fn negated(self) -> Result<Self> {
        self.change_sign(0)
    }
    pub(crate) fn same_bits(&self, rhs: &Self) -> bool {
        self.bits().eq(rhs.bits())
    }
    pub(crate) fn cast<U: DType>(&self) -> Result<Scalar<D, U>> {
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            return crate::accelerator::convert(&[*self])
                .map(|v| v[0])
                .map_err(|e| e.at(Vec::new()));
        }
        let mut out = Scalar::<D, U>::zero();
        for (target, bits) in out.parts.as_mut().iter_mut().zip(self.bits()) {
            *target = U::decode(convert(bits, T::FORMAT, U::FORMAT)?);
        }
        Ok(out)
    }
    pub(crate) fn compare(&self, rhs: &Self) -> Result<std::cmp::Ordering> {
        if D::COUNT == 1 {
            let (a, b) = (self.parts.as_ref()[0], rhs.parts.as_ref()[0]);
            let cmp = if matches!(T::FORMAT, crate::Format::Binary { .. }) {
                crate::encoding::compare_float(T::FORMAT, T::bits(a), T::bits(b))
            } else {
                a.partial_cmp(&b)
            };
            if let Some(order) = cmp {
                return Ok(order);
            }
        }
        Err(Error::new(
            "compare",
            Category::Unsupported,
            Reason::NoKernel,
            "unordered components",
        ))
    }
    /// Test stored components directly. Squaring a nonzero divisor can underflow.
    #[inline]
    pub(crate) fn is_zero_value(&self) -> bool {
        let mask = match T::FORMAT {
            crate::Format::Binary { .. } => (1u128 << (T::FORMAT.bits() - 1)) - 1,
            _ => u128::MAX,
        };
        self.bits().all(|v| v & mask == 0)
    }
    /// An infinite factor has no product with a zero component. A complex
    /// product evaluates every pairing of real and imaginary components.
    #[inline]
    pub(crate) fn invalid_product(&self, rhs: &Self) -> bool {
        let crate::Format::Binary {
            exponent,
            fraction,
            finite_only: false,
        } = T::FORMAT
        else {
            return false;
        };
        let inf = ((1u128 << exponent) - 1) << fraction;
        let mask = (1u128 << (exponent + fraction)) - 1;
        let zero = |x: &Self| x.bits().any(|v| v & mask == 0);
        let infinite = |x: &Self| x.bits().any(|v| v & mask == inf);
        (infinite(self) && zero(rhs)) || (infinite(rhs) && zero(self))
    }
    /// Fast preflight shared with kernels that subsequently write without rollback.
    #[inline]
    pub(crate) fn check_binary(&self, op: Op, rhs: &Self) -> Result<()> {
        let (reason, detail) = match op {
            Op::Divide if rhs.is_zero_value() => {
                (Reason::DivisionByZero, "divisor must be nonzero")
            }
            Op::Multiply if self.invalid_product(rhs) => {
                (Reason::UndefinedProduct, "zero times infinity")
            }
            _ => return Ok(()),
        };
        Err(Error::new(
            op.name(),
            Category::Arithmetic,
            reason,
            format!("{} {detail}", T::NAME),
        ))
    }
    /// Scalar kernel with no runtime lookup. The calling bulk operation supplies coordinates.
    pub(crate) fn binary(self, op: Op, rhs: Self) -> Result<Self> {
        self.check_binary(op, &rhs)?;
        let (x, y) = (self.parts.as_ref(), rhs.parts.as_ref());
        let mut value = Self::zero();
        let out = value.parts.as_mut();
        if D::COUNT == 1 || matches!(op, Op::Add | Op::Subtract) {
            for i in 0..D::COUNT {
                out[i] = T::apply(op, x[i], y[i])?;
            }
        } else {
            let mul = |a, b| T::apply(Op::Multiply, a, b);
            let add = |a, b| T::apply(Op::Add, a, b);
            let sub = |a, b| T::apply(Op::Subtract, a, b);
            let (a, b, c, d) = (x[0], x[1], y[0], y[1]);
            match op {
                Op::Multiply => {
                    out[0] = sub(mul(a, c)?, mul(b, d)?)?;
                    out[1] = add(mul(a, d)?, mul(b, c)?)?;
                }
                Op::Divide => {
                    if let Some([real, imaginary]) = T::complex_quotient(a, b, c, d) {
                        out[0] = real;
                        out[1] = imaginary;
                        return Ok(value);
                    }
                    let norm = add(mul(c, c)?, mul(d, d)?)?;
                    out[0] = T::apply(op, add(mul(a, c)?, mul(b, d)?)?, norm)?;
                    out[1] = T::apply(op, sub(mul(b, c)?, mul(a, d)?)?, norm)?;
                }
                _ => unreachable!(),
            }
        }
        Ok(value)
    }
}
/// Native literals are compiled at the requested dtype. Other encodings require a bit pattern.
pub trait NativeLiteral: DType {}
macro_rules! native {($($t:ident),*)=>{$(impl NativeLiteral for crate::$t{})*}}
native!(
    I8, I16, I32, I64, I128, Isize, U8, U16, U32, U64, U128, Usize, F32, F64
);

/// Construct a checked numerical literal. Use the bits form for explicit encodings.
///
/// ```
/// # use wishbone::prelude::*;
/// # fn main()->wishbone::Result<()> {
/// Runtime::DEFAULT.start()?;
/// let a = scalar!(Real, F64, 0.5)?;
/// let z = scalar!(Complex, F32, 3.0, 4.0)?;
/// let h = scalar!(Real, F16, bits 0x3c00)?;
/// # Ok(()) }
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// let a = scalar!(Real, F32, 1.0).unwrap();
/// let b = scalar!(Real, F64, 1.0).unwrap();
/// let _ = (&a).result_in(NEW_OBJ).scalar_addition(&b);
/// ```
#[macro_export]
macro_rules! scalar{
    ($d:ty,$t:ty,bits $($n:literal),+ $(,)?)=>{ $crate::prelude::Scalar::<$d,$t>::__bits([$($n),+]) };
    ($d:ty,$t:ty,$($n:literal),+ $(,)?)=>{ $crate::prelude::Scalar::<$d,$t>::__literal([$($n),+]) };
}
impl<D: Domain, T: DType> ResultIn<SameObject> for Scalar<D, T> {
    type Chain = Calculation<Self, Transfer<Self>>;
    fn result_in(self, _: SameObject) -> Self::Chain {
        Calculation::new(Transfer(self))
    }
}
type Next<D, T, S> = Calculation<Scalar<D, T>, <S as Slot<Scalar<D, T>>>::Next>;
impl<D: Domain, T: DType, S: Slot<Scalar<D, T>>> Calculation<Scalar<D, T>, S> {
    fn binary(self, rhs: &Scalar<D, T>, op: Op) -> Result<Next<D, T, S>> {
        self.step(op.name(), |x| {
            run(op.name(), None, T::NAME, 1, || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    return Ok(crate::accelerator::dispatch::<D, T, D>(
                        crate::accelerator::binary_op(op),
                        [1; 4],
                        &[*x],
                        &[*rhs],
                        1,
                    )?[0]);
                }
                x.binary(op, *rhs)
            })
        })
    }
    /// Negate all components without changing their dtype.
    pub fn additive_inverse(self) -> Result<Next<D, T, S>> {
        self.step("additive_inverse", |x| {
            run("additive_inverse", None, T::NAME, 1, || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    return Ok(crate::accelerator::unary(&[*x], crate::unary::Unary::Negate)?[0]);
                }
                x.negated()
            })
        })
    }
    /// Reverse only the imaginary component's sign.
    pub fn complex_conjugate(self) -> Result<Next<D, T, S>> {
        self.step("complex_conjugate", |x| {
            run("complex_conjugate", None, T::NAME, 1, || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    return Ok(
                        crate::accelerator::unary(&[*x], crate::unary::Unary::Conjugate)?[0],
                    );
                }
                x.conjugate()
            })
        })
    }
    /// Sum two values of the same type.
    pub fn scalar_addition(self, rhs: &Scalar<D, T>) -> Result<Next<D, T, S>> {
        self.binary(rhs, Op::Add)
    }
    /// Subtract the argument from the receiver.
    pub fn scalar_subtraction(self, rhs: &Scalar<D, T>) -> Result<Next<D, T, S>> {
        self.binary(rhs, Op::Subtract)
    }
    /// Multiply in the declared mathematical domain.
    pub fn scalar_multiplication(self, rhs: &Scalar<D, T>) -> Result<Next<D, T, S>> {
        self.binary(rhs, Op::Multiply)
    }
    /// Divide. Integer division requires an integral quotient.
    pub fn scalar_division(self, rhs: &Scalar<D, T>) -> Result<Next<D, T, S>> {
        self.binary(rhs, Op::Divide)
    }
}
impl<D: Domain, T: DType, S: Independent<Scalar<D, T>>> Calculation<Scalar<D, T>, S> {
    /// Convert to another encoding, rounding in-range values to nearest with ties to even.
    pub fn convert<U: DType>(self, _: U) -> Result<Output<Scalar<D, U>>> {
        let _placement = self.enter("convert")?;
        run("convert", None, T::NAME, 1, || {
            self.slot.get().cast().map(Output::ready)
        })
    }
    /// Create an independent value with identical component bits.
    pub fn copy(self) -> Result<Output<Scalar<D, T>>> {
        let _placement = self.enter("copy")?;
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            return run("copy", None, T::NAME, 1, || {
                self.slot.get().cast().map(Output::ready)
            });
        }
        Ok(Output::ready(*self.slot.get()))
    }
}
impl<D: Domain, T: DType> Calculation<Scalar<D, T>, Transfer<Scalar<D, T>>> {
    /// Keep the mathematical object and change its component dtype. Failure returns the input.
    pub fn convert<U: DType>(self, _: U) -> Recovery<Scalar<D, T>, Scalar<D, U>> {
        self.transfer("convert", |input| {
            run("convert", None, T::NAME, 1, || input.cast())
        })
    }
    fn arithmetic(self, rhs: &Scalar<D, T>, op: Op) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.update_owner(op.name(), |input| {
            input
                .result_in(crate::SAME_OBJ)
                .binary(rhs, op)
                .map(|x| x.finish())
        })
    }
    /// Negate this value, retaining ownership on failure.
    pub fn additive_inverse(self) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.update_owner("additive_inverse", |input| {
            input
                .result_in(crate::SAME_OBJ)
                .additive_inverse()
                .map(|x| x.finish())
        })
    }
    /// Conjugate this value, retaining ownership on failure.
    pub fn complex_conjugate(self) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.update_owner("complex_conjugate", |input| {
            input
                .result_in(crate::SAME_OBJ)
                .complex_conjugate()
                .map(|x| x.finish())
        })
    }
    /// Add to the transferred value, retaining ownership on failure.
    pub fn scalar_addition(self, rhs: &Scalar<D, T>) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.arithmetic(rhs, Op::Add)
    }
    /// Subtract from the transferred value.
    pub fn scalar_subtraction(self, rhs: &Scalar<D, T>) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.arithmetic(rhs, Op::Subtract)
    }
    /// Multiply the transferred value.
    pub fn scalar_multiplication(self, rhs: &Scalar<D, T>) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.arithmetic(rhs, Op::Multiply)
    }
    /// Divide the transferred value.
    pub fn scalar_division(self, rhs: &Scalar<D, T>) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.arithmetic(rhs, Op::Divide)
    }
}
