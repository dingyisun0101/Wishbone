use super::*;
use num_rational::BigRational;
use num_traits::ToPrimitive;
/// Exact reduced ratio with signed 128-bit numerator and positive denominator.
/// Arithmetic uses wide intermediates and checks the reduced result.
#[derive(Clone, Copy, Debug, PartialEq)]
pub struct Rational {
    numerator: R<I128>,
    denominator: R<I128>,
}
impl Rational {
    /// Reduce the ratio and canonicalize its sign.
    pub fn new(numerator: R<I128>, denominator: R<I128>) -> Result<Self> {
        check(denominator.parts[0] != 0, "zero denominator")?;
        Self::reduce(
            Self {
                numerator,
                denominator,
            }
            .ratio(),
        )
    }
    fn ratio(&self) -> BigRational {
        BigRational::new(
            self.numerator.parts[0].into(),
            self.denominator.parts[0].into(),
        )
    }
    fn reduce(x: BigRational) -> Result<Self> {
        let bound = || invalid("reduced ratio exceeds I128");
        Ok(Self {
            numerator: r(x.numer().to_i128().ok_or_else(bound)?),
            denominator: r(x.denom().to_i128().ok_or_else(bound)?),
        })
    }
    /// Numerator and positive denominator, in that order.
    pub fn terms(&self) -> [R<I128>; 2] {
        [self.numerator, self.denominator]
    }
}
/// Operation on exact rational numbers.
pub enum RationalOperation {
    /// Add the operands.
    Addition,
    /// Subtract the right operand.
    Subtraction,
    /// Multiply the operands.
    Multiplication,
    /// Divide by a nonzero right operand.
    Division,
}
impl<S: Slot<Rational>> Calculation<Rational, S> {
    /// Evaluate the chosen operation exactly, checking only the reduced result.
    pub fn rational_arithmetic(
        self,
        op: RationalOperation,
        rhs: &Rational,
    ) -> Result<Calculation<Rational, S::Next>> {
        self.step("rational_arithmetic", |x| {
            cpu::<I128, _>("rational_arithmetic", 1, || {
                let a = x.ratio();
                let b = rhs.ratio();
                Rational::reduce(match op {
                    RationalOperation::Addition => a + b,
                    RationalOperation::Subtraction => a - b,
                    RationalOperation::Multiplication => a * b,
                    RationalOperation::Division => {
                        check(!b.is_zero(), "zero rational divisor")?;
                        a / b
                    }
                })
            })
        })
    }
}
impl<S: Independent<Rational>> Calculation<Rational, S> {
    /// Explicit binary approximation. Round the ratio directly in the target precision.
    pub fn rational_approximation<T: Precision>(self, _: T) -> Result<Output<R<T>>> {
        let _placement = self.enter("rational_approximation")?;
        let value = self.slot.get();
        cpu::<T, _>("rational_approximation", 1, || {
            let mut x = rug::Float::with_val(256, value.numerator.parts[0]);
            x /= value.denominator.parts[0];

            let out: T::Word = match T::NAME {
                "F32" => NumCast::from(x.to_f32()),
                "F64" => NumCast::from(x.to_f64()),
                _ => None,
            }
            .ok_or_else(|| invalid("unrepresentable ratio"))?;
            check(out.is_finite(), "unrepresentable ratio")?;
            Ok(Output::ready(r(out)))
        })
    }
}
impl<T: Precision, S: Slot<Scalar<Real, T>>> Calculation<Scalar<Real, T>, S> {
    /// exp(x) − 1 evaluated without cancellation near zero.
    pub fn exponential_minus_one(self) -> Result<Calculation<R<T>, S::Next>> {
        self.step("exponential_minus_one", |v| {
            cpu::<T, _>("exponential_minus_one", 1, || {
                let y = v.parts[0].exp_m1();
                check(y.is_finite() && v.is_finite(), "nonfinite exponential")?;
                Ok(r(y))
            })
        })
    }
}
