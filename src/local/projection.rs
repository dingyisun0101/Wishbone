//! The expression's codomain determines the result. Changing the domain
//! cannot write into a borrowed complex receiver.
use super::*;
use crate::accelerator::Route;
use crate::{
    Calculation, Complex, Family, Matrix, Property, Real, Vector, ViewMut,
    destination::{Independent, Output},
};
#[doc(hidden)]
pub trait Apply<C, D: Domain, T: DType, const N: usize, R> {
    type Mapped;
    fn apply(self, chain: C, same: impl FnOnce(C, Expression<D, T, 0>) -> R) -> Self::Mapped;
}
impl<C, D: Domain, T: DType, const N: usize, R> Apply<C, D, T, N, R> for Expression<D, T, 0> {
    type Mapped = R;
    fn apply(self, chain: C, same: impl FnOnce(C, Expression<D, T, 0>) -> R) -> R {
        same(chain, self)
    }
}
/// Real-valued final expression on complex input.
pub struct Modulus<T: DType>(Expression<Complex, T, 0>, bool);
impl<T: DType> Expression<Complex, T, 0> {
    /// Modulus of each complex value. The output retains the component encoding.
    pub fn magnitude(&self) -> Modulus<T> {
        Modulus(self.clone(), false)
    }
    /// Sum of the component squares, rounded once.
    pub fn squared_magnitude(&self) -> Modulus<T> {
        Modulus(self.clone(), true)
    }
}
#[doc(hidden)]
pub trait Project<T: DType, const N: usize> {
    type RealObject;
    fn input(&self) -> View<'_, Complex, T, N>;
    fn wrap_real(t: Tensor<Real, T, N>) -> Self::RealObject;
}
macro_rules! tensor {
    ($view:ty) => {
        impl<T: DType, const N: usize> Project<T, N> for $view {
            type RealObject = Tensor<Real, T, N>;
            fn input(&self) -> View<'_, Complex, T, N> {
                self.as_view()
            }
            fn wrap_real(t: Tensor<Real, T, N>) -> Self::RealObject {
                t
            }
        }
    };
}
tensor!(Tensor<Complex,T,N>);
tensor!(View<'_, Complex, T, N>);
tensor!(ViewMut<'_, Complex, T, N>);
impl<T: DType, B: TensorSource<Complex, T, 1>> Project<T, 1> for Vector<Complex, T, B> {
    type RealObject = Vector<Real, T>;
    fn input(&self) -> View<'_, Complex, T, 1> {
        self.as_tensor()
    }
    fn wrap_real(t: Tensor<Real, T, 1>) -> Self::RealObject {
        Vector::wrap(t)
    }
}
impl<T: DType, B: TensorSource<Complex, T, 2>> Project<T, 2> for Matrix<Complex, T, B> {
    type RealObject = Matrix<Real, T>;
    fn input(&self) -> View<'_, Complex, T, 2> {
        self.as_tensor()
    }
    fn wrap_real(t: Tensor<Real, T, 2>) -> Self::RealObject {
        Matrix::wrap(t, Property::GENERAL)
    }
}
macro_rules! family {
    ($object:ident) => {
        impl<T: DType, B: TensorSource<Complex, T, N>, const N: usize> Project<T, N>
            for Family<$object<Complex, T>, N, B>
        {
            type RealObject = Family<$object<Real, T>, N>;
            fn input(&self) -> View<'_, Complex, T, N> {
                self.as_tensor()
            }
            fn wrap_real(t: Tensor<Real, T, N>) -> Self::RealObject {
                Family::wrap(t)
            }
        }
    };
}
family!(Scalar);
family!(Vector);
family!(Matrix);
impl<C: Project<T, N>, S: Independent<C>, T: DType, const N: usize, R>
    Apply<Calculation<C, S>, Complex, T, N, R> for Modulus<T>
{
    type Mapped = Result<Output<C::RealObject>>;
    fn apply(
        self,
        chain: Calculation<C, S>,
        _: impl FnOnce(Calculation<C, S>, Expression<Complex, T, 0>) -> R,
    ) -> Self::Mapped {
        let _scope = chain.enter(Route::Pointwise("map"))?;
        let v = chain.slot.get().input();
        let n = length(&v.plan.axes)?;
        runtime::run("map", Some(v.storage.id.observe()), T::NAME, n, || {
            #[cfg(feature = "cuda")]
            if crate::accelerator::required() {
                return Err(crate::policy::unsupported("complex magnitude on device"));
            }
            let values = if matches!(self.0.0.as_slice(), [Step::Sample(_)]) {
                None
            } else {
                Some(Program::map(|_| self.0).evaluate(&v)?)
            };
            let out = crate::cpu::generate(n, 8, |i| {
                let x = values.as_ref().map_or_else(|| v.get(i), |y| y[i]);
                crate::value_math::modulus(x, self.1)
                    .map_err(|e| e.at(coords(&v.plan.axes, i).to_vec()))
            })?;
            let t = Tensor {
                lineage: v.plan.lineage(),
                axes: v.plan.axes,
                storage: Storage::dense(Owner::fresh(), out)?,
            };
            Ok(Output::ready(C::wrap_real(t)))
        })
    }
}
