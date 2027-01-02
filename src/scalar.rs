//! Typed numerical entries. The same component kernels serve standalone and bulk operations.
use crate::accelerator::Route;
use crate::{
    Calculation, Category, DType, Error, Reason, Result, ResultIn,
    destination::{Independent, Output, Recovery, SameObject, Slot, Transfer},
    dtype::Op,
    encoding::convert,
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
    /// Assemble one or two wrapped real components directly. Sampling from
    /// `Random` instead returns `Result` and requires an active runtime.
    #[expect(
        clippy::new_ret_no_self,
        reason = "the sealed input selects Self or Result<Self>"
    )]
    pub fn new<I: crate::random::ScalarInput<D, T>>(parts: I) -> I::Output {
        parts.build()
    }
    /// Ordered real components with the original bits.
    pub fn components(&self) -> D::Parts<Scalar<Real, T>> {
        D::array(|i| Scalar {
            parts: [self.parts.as_ref()[i]],
        })
    }
    #[doc(hidden)]
    pub fn __native(parts: D::Parts<T::Word>) -> Self
    where
        T: NativeLiteral,
    {
        Self { parts }
    }
    #[doc(hidden)]
    pub fn __bits(parts: D::Parts<T::Bits>) -> Self {
        Self {
            parts: D::array(|i| T::from_bits(parts.as_ref()[i])),
        }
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
    pub(crate) fn binary_issue(&self, op: Op, rhs: &Self) -> Option<(Reason, &'static str)> {
        Some(match op {
            Op::Divide if rhs.is_zero_value() => {
                (Reason::DivisionByZero, "divisor must be nonzero")
            }
            Op::Multiply if self.invalid_product(rhs) => {
                (Reason::UndefinedProduct, "zero times infinity")
            }
            _ => return None,
        })
    }
    pub(crate) fn check_binary(&self, op: Op, rhs: &Self) -> Result<()> {
        let Some((reason, detail)) = self.binary_issue(op, rhs) else {
            return Ok(());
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
        self.binary_validated(op, rhs)
    }
    /// Caller has checked the shared mathematical preconditions with `binary_issue`.
    pub(crate) fn binary_validated(self, op: Op, rhs: Self) -> Result<Self> {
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
impl<T: NativeLiteral> Scalar<Real, T> {
    /// Copy the exact Rust value of a real scalar for external I/O.
    ///
    /// This reverses native `scalar!` construction without conversion,
    /// rounding, allocation, or access to a runtime. Packed encodings
    /// without a matching native Rust type do not provide this method.
    #[inline]
    pub fn native(self) -> T::Word {
        self.parts[0]
    }
}
macro_rules! native {($($t:ident),*)=>{$(impl NativeLiteral for crate::$t{})*}}
native!(
    I8, I16, I32, I64, I128, Isize, U8, U16, U32, U64, U128, Usize, F32, F64
);

/// Construct a scalar directly from literals or native expressions of the exact
/// component type. Each expression is evaluated once, in mathematical order.
/// The `bits` form accepts unsigned words of exactly the encoded width.
/// Construction never starts or consults the runtime.
///
/// ```
/// use wishbone::prelude::*;
/// let amplitude = 0.5_f64;
/// let a = scalar!(Real, F64, amplitude);
/// let z = scalar!(Complex, F32, 3.0, 4.0);
/// let word = 0x3c00_u16;
/// let h = scalar!(Real, F16, bits word);
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// let x = 1.0_f32;
/// let _ = scalar!(Real, F64, x);
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// let _ = scalar!(Real, F16, bits 1_u32);
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// let _ = scalar!(Real, F16, 1_u16);
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// let _ = scalar!(Complex, F64, 1.0);
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// let a = scalar!(Real, F32, 1.0);
/// let b = scalar!(Real, F64, 1.0);
/// let _ = (&a).result_in(NEW_OBJ).scalar_addition(&b);
/// ```
#[macro_export]
macro_rules! scalar {
    ($d:ty, $t:ty, bits $($word:expr),+ $(,)?) => {
        $crate::prelude::Scalar::<$d, $t>::__bits([$($word),+])
    };
    ($d:ty, $t:ty, $($value:expr),+ $(,)?) => {
        $crate::prelude::Scalar::<$d, $t>::__native([$($value),+])
    };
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
        self.scalar_step(Route::Pointwise(op.name()), T::NAME, |x| {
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
    }
    /// Negate all components without changing their dtype.
    pub fn additive_inverse(self) -> Result<Next<D, T, S>> {
        self.scalar_step(Route::Pointwise("additive_inverse"), T::NAME, |x| {
            #[cfg(feature = "cuda")]
            if crate::accelerator::required() {
                return Ok(crate::accelerator::unary(&[*x], crate::unary::Unary::Negate)?[0]);
            }
            x.negated()
        })
    }
    /// Reverse only the imaginary component's sign.
    pub fn complex_conjugate(self) -> Result<Next<D, T, S>> {
        self.scalar_step(Route::Pointwise("complex_conjugate"), T::NAME, |x| {
            #[cfg(feature = "cuda")]
            if crate::accelerator::required() {
                return Ok(crate::accelerator::unary(&[*x], crate::unary::Unary::Conjugate)?[0]);
            }
            x.conjugate()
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
        self.scalar_output(Route::Structural("convert"), T::NAME, |input| input.cast())
    }
    /// Create an independent value with identical component bits.
    pub fn copy(self) -> Result<Output<Scalar<D, T>>> {
        self.scalar_output(Route::Structural("copy"), T::NAME, |input| {
            #[cfg(feature = "cuda")]
            if crate::accelerator::required() {
                return input.cast();
            }
            Ok(*input)
        })
    }
}
impl<D: Domain, T: DType> Calculation<Scalar<D, T>, Transfer<Scalar<D, T>>> {
    /// Keep the mathematical object and change its component dtype. Failure returns the input.
    pub fn convert<U: DType>(self, dtype: U) -> Recovery<Scalar<D, T>, Scalar<D, U>> {
        self.recover_scalar(|x| x.convert(dtype))
    }
    fn arithmetic(self, rhs: &Scalar<D, T>, op: Op) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.recover_scalar(|x| x.binary(rhs, op))
    }
    /// Negate this value, retaining ownership on failure.
    pub fn additive_inverse(self) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.recover_scalar(|x| x.additive_inverse())
    }
    /// Conjugate this value, retaining ownership on failure.
    pub fn complex_conjugate(self) -> Recovery<Scalar<D, T>, Scalar<D, T>> {
        self.recover_scalar(|x| x.complex_conjugate())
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
