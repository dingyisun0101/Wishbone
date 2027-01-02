//! Type-changing transitions for mathematical wrappers. The tensor owns
//! numerical conversion. The wrapper retains its role and validates declarations.
use crate::accelerator::Route;
use crate::{
    Calculation, DType, Domain, Family, Matrix, NEW_OBJ, Pairing, Result, ResultIn, SAME_OBJ,
    Scalar, Tensor, TensorSource, Vector,
    destination::{Independent, Output, Recovery, SameObject, Transfer},
    family::MemberType,
    unary::Unary,
};

fn convert<D: Domain, T: DType, U: DType, const N: usize>(
    source: &impl TensorSource<D, T, N>,
    dtype: U,
    same: bool,
) -> Result<Tensor<D, U, N>> {
    if let Some(t) = source.owner() {
        t.observed("convert", || t.converted(t.identity(same)))
    } else {
        Ok((&source.as_view())
            .result_in(NEW_OBJ)
            .convert(dtype)?
            .finish())
    }
}

impl<D: Domain, T: DType, B: TensorSource<D, T, 1>> Vector<D, T, B> {
    fn converted<U: DType>(&self, u: U, same: bool) -> Result<Vector<D, U>> {
        Ok(Vector::wrap(convert(&self.data, u, same)?))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>> Matrix<D, T, B> {
    fn converted<U: DType>(&self, u: U, same: bool) -> Result<Matrix<D, U>> {
        let mut result = Matrix::wrap(convert(&self.data, u, same)?, self.describe().properties);
        result.refresh();
        Ok(result)
    }
}

macro_rules! after_conversion {
    ($owner:ty,$d:ty,$t:ty)=>{
        crate::unary::methods!(Scalar<$d,$t>,Recovery<$owner,$owner>);
        fn unary(self,op:Unary<$d,$t>)->Recovery<$owner,$owner>{
            self.update_owner(Route::Pointwise(op.name()), |x|x.result_in(SAME_OBJ).unary(op).map(|c|c.finish()))
        }
        /// Add an aligned operand after conversion.
        pub fn componentwise_addition(self,rhs:&$owner,pairing:Pairing)->Recovery<$owner,$owner>{
            self.update_owner(Route::Pointwise("componentwise_addition"), |x|x.result_in(SAME_OBJ).componentwise_addition(rhs,pairing).map(|c|c.finish()))
        }
        /// Subtract an aligned operand after conversion.
        pub fn componentwise_subtraction(self,rhs:&$owner,pairing:Pairing)->Recovery<$owner,$owner>{
            self.update_owner(Route::Pointwise("componentwise_subtraction"), |x|x.result_in(SAME_OBJ).componentwise_subtraction(rhs,pairing).map(|c|c.finish()))
        }
        /// Multiply corresponding entries after conversion.
        pub fn componentwise_multiplication(self,rhs:&$owner,pairing:Pairing)->Recovery<$owner,$owner>{
            self.update_owner(Route::Pointwise("componentwise_multiplication"), |x|x.result_in(SAME_OBJ).componentwise_multiplication(rhs,pairing).map(|c|c.finish()))
        }
        /// Divide corresponding entries after conversion.
        pub fn componentwise_division(self,rhs:&$owner,pairing:Pairing)->Recovery<$owner,$owner>{
            self.update_owner(Route::Pointwise("componentwise_division"), |x|x.result_in(SAME_OBJ).componentwise_division(rhs,pairing).map(|c|c.finish()))
        }
    }
}
macro_rules! object {
    ($object:ident,$n:literal)=>{
        impl<D:Domain,T:DType,B:TensorSource<D,T,$n>,S:Independent<$object<D,T,B>>>
        Calculation<$object<D,T,B>,S>{
            /// Convert visible entries into an independent object of the requested dtype.
            pub fn convert<U:DType>(self,u:U)->Result<Output<$object<D,U>>>{
                let _placement=self.enter(Route::Structural("convert"))?;
                self.slot.get().converted(u,S::SAME).map(Output::ready)
            }
        }
        impl<D:Domain,T:DType> ResultIn<SameObject> for $object<D,T>{
            type Chain=Calculation<Self,Transfer<Self>>;
            fn result_in(self,_:SameObject)->Self::Chain{ Calculation::new(Transfer(self)) }
        }
        impl<D:Domain,T:DType> Calculation<$object<D,T>,Transfer<$object<D,T>>>{
            /// Rebind this owner with a different component dtype, retaining its identity.
            pub fn convert<U:DType>(self,u:U)->Recovery<$object<D,T>,$object<D,U>>{
                self.transfer(Route::Structural("convert"),|x|x.converted(u,true))
            }
            after_conversion!($object<D,T>,D,T);
        }
    };
}
object!(Vector, 1);
object!(Matrix, 2);

type Converted<M, U, const N: usize> = Family<<M as MemberType>::Converted<U>, N>;
impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>, S: Independent<Family<M, N, B>>>
    Calculation<Family<M, N, B>, S>
{
    /// Convert every visible member while preserving all family and member axes.
    pub fn convert<U: DType>(self, u: U) -> Result<Output<Converted<M, U, N>>> {
        let _placement = self.enter(Route::Structural("convert"))?;
        convert(&self.slot.get().data, u, S::SAME)
            .map(|data| {
                let out: Converted<M, U, N> =
                    Family::with_declarations(data, self.slot.get().declarations.independent());
                out.refresh_members();
                out
            })
            .map(Output::ready)
    }
}
impl<M: MemberType, const N: usize> ResultIn<SameObject> for Family<M, N> {
    type Chain = Calculation<Self, Transfer<Self>>;
    fn result_in(self, _: SameObject) -> Self::Chain {
        Calculation::new(Transfer(self))
    }
}
impl<M: MemberType, const N: usize> Calculation<Family<M, N>, Transfer<Family<M, N>>> {
    /// Convert all members together. Recover the unchanged input on failure.
    pub fn convert<U: DType>(self, u: U) -> Recovery<Family<M, N>, Converted<M, U, N>> {
        self.transfer(Route::Structural("convert"), |x| {
            convert(&x.data, u, true).map(|data| {
                let out: Converted<M, U, N> =
                    Family::with_declarations(data, x.declarations.independent());
                out.refresh_members();
                out
            })
        })
    }
    after_conversion!(Family<M,N>,M::D,M::T);
}
