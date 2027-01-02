//! Stable Euclidean and Frobenius norms. A family reduces each member separately.
//! Long native norms use fixed groups of components in their original dtype.
use crate::accelerator::Route;
use crate::{
    Calculation, Category, DType, Domain, Error, Family, Matrix, Real, Reason, Result, Scalar,
    Storage, Tensor, TensorSource, Vector, View, ViewMut, cpu,
    destination::{Independent, Output},
    dtype::Op,
    family::MemberType,
    index::{length, mismatch},
    runtime::{Owner, run},
    view::{Writable, commit_allocated},
};

fn norms<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    members: usize,
) -> Result<Vec<Scalar<Real, T>>> {
    // Check eligibility even for an empty family or a zero-component vector.
    if !T::NATIVE_FLOAT {
        return Err(Error::new(
            "norm",
            Category::Unsupported,
            Reason::NoKernel,
            T::NAME,
        ));
    }
    let count = length(&v.plan.axes[..members])?;
    let width = length(&v.plan.axes[members..])?;
    #[cfg(feature = "cuda")]
    if width > 0
        && (crate::accelerator::required()
            || (count == 1
                && crate::accelerator::prefer_reduction(crate::accelerator::Op::Norm, v, width, 1)))
    {
        use crate::accelerator::{self as gpu, Op};
        return gpu::cached(
            Op::Norm,
            [count, width, 1, 1],
            &gpu::values(v)?,
            &[],
            count,
            [gpu::key(v), None],
        );
    }
    if let Some(lengths) = cpu::norm::lengths(v, count, width)? {
        return Ok(lengths);
    }
    cpu::generate(count, width, |m| {
        let mut norm = Scalar::<Real, T>::zero();
        for i in m * width..(m + 1) * width {
            for &part in v.get(i).parts.as_ref() {
                norm.parts[0] = T::hypot(norm.parts[0], part)?;
            }
        }
        Ok(norm)
    })
}
fn member_norms<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    members: usize,
) -> Result<Storage<Real, T>> {
    #[cfg(feature = "cuda")]
    if crate::accelerator::required() && T::NATIVE_FLOAT {
        use crate::accelerator as gpu;
        let width = length(&v.plan.axes[members..])?;
        if width > 0 {
            let count = length(&v.plan.axes[..members])?;
            let values = gpu::retained(
                gpu::Op::Norm,
                [count, width, 1, 1],
                &gpu::values(v)?,
                &[],
                count,
                [gpu::key(v), None],
            )?;
            return Ok(Storage::allocated(Owner::fresh(), values));
        }
    }
    Storage::dense(Owner::fresh(), norms(v, members)?)
}
fn single<D: Domain, T: DType, const N: usize>(
    operation: &'static str,
    v: View<'_, D, T, N>,
) -> Result<Output<Scalar<Real, T>>> {
    run(
        operation,
        Some(v.storage.id.observe()),
        T::NAME,
        length(&v.plan.axes)?,
        || norms(&v, 0).map(|a| Output::ready(a[0])),
    )
}
fn normalized<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    members: usize,
) -> Result<crate::memory::Allocation<Scalar<D, T>>> {
    let width = length(&v.plan.axes[members..])?;
    #[cfg(feature = "cuda")]
    if crate::accelerator::required() && width > 0 && T::NATIVE_FLOAT {
        use crate::accelerator::{self as gpu, Op};
        let count = length(&v.plan.axes[..members])?;
        return gpu::retained(
            Op::Normalize,
            [count, width, 1, 1],
            &gpu::values(v)?,
            &[],
            count * width,
            [gpu::key(v), None],
        )
        .map_err(|e| {
            if e.reason != Reason::OutOfRange || e.coordinate.is_empty() {
                return e;
            }
            let mut flat = e.coordinate[0] - 1;
            let mut pos = vec![0; members];
            for i in (0..members).rev() {
                pos[i] = flat % v.plan.axes[i].len + 1;
                flat /= v.plan.axes[i].len;
            }
            e.at(pos)
        });
    }
    let sizes = norms(v, members)?;
    let crate::Format::Binary {
        fraction, exponent, ..
    } = T::FORMAT
    else {
        unreachable!()
    };
    let mask = (1u128 << exponent) - 1;
    for (m, norm) in sizes.iter().enumerate() {
        if *norm == Scalar::zero() || (T::bits(norm.parts[0]) >> fraction) & mask == mask {
            let mut pos = vec![0; members];
            let mut flat = m;
            for i in (0..members).rev() {
                pos[i] = flat % v.plan.axes[i].len + 1;
                flat /= v.plan.axes[i].len;
            }
            return Err(Error::new(
                "normalize",
                Category::Arithmetic,
                Reason::OutOfRange,
                "a finite nonzero norm is required",
            )
            .at(pos));
        }
    }
    if D::COUNT == 1
        && sizes.len() == 1
        && let Some(values) = v.dense()
    {
        let mut divisor = Scalar::<D, T>::zero();
        divisor.parts.as_mut()[0] = sizes[0].parts[0];
        return cpu::dense_output(values, &[divisor], Op::Divide, |_, e| e)
            .and_then(crate::memory::Allocation::from_vec);
    }
    cpu::generate(length(&v.plan.axes)?, 1, |i| {
        let mut entry = v.get(i);
        let divisor = sizes[i / width].parts[0];
        for part in entry.parts.as_mut() {
            *part = T::apply(Op::Divide, *part, divisor)?;
        }
        Ok(entry)
    })
    .and_then(crate::memory::Allocation::from_vec)
}
fn independent<D: Domain, T: DType, const N: usize>(
    operation: &'static str,
    v: View<'_, D, T, N>,
    members: usize,
    same: bool,
) -> Result<Tensor<D, T, N>> {
    run(
        operation,
        Some(v.storage.id.observe()),
        T::NAME,
        length(&v.plan.axes)?,
        || {
            let id = if same {
                v.storage.id.clone()
            } else {
                Owner::fresh()
            };
            Ok(Tensor {
                storage: Storage::allocated(id, normalized(&v, members)?),
                lineage: v.plan.lineage(),
                axes: v.plan.axes.clone(),
            })
        },
    )
}
fn update<D: Domain, T: DType, const N: usize>(
    operation: &'static str,
    v: ViewMut<'_, D, T, N>,
    members: usize,
) -> Result<()> {
    run(
        operation,
        Some(v.storage.id.observe()),
        T::NAME,
        length(&v.plan.axes)?,
        || {
            let values = normalized(&v.as_view(), members)?;
            commit_allocated(v.storage, &v.plan, values)
        },
    )
}
macro_rules! tensor_norm {
    ($source:ty $(,$l:lifetime)?) => {
        impl<$($l,)? D: Domain, T: DType, const N: usize, S: Independent<$source>> Calculation<$source, S> {
            /// Frobenius norm of all visible entries, in the same real component dtype.
            pub fn frobenius_norm(self) -> Result<Output<Scalar<Real, T>>> {
                let _placement=self.enter(Route::Reduction("frobenius_norm"))?;
                single("frobenius_norm", self.slot.get().as_view())
            }
            /// Divide each entry by the Frobenius norm of the visible tensor.
            pub fn frobenius_normalization(self) -> Result<Output<Tensor<D, T, N>>> {
                let _placement=self.enter(Route::Reduction("frobenius_normalization"))?;
                independent("frobenius_normalization", self.slot.get().as_view(), 0, S::SAME).map(Output::ready)
            }
        }
    };
}
tensor_norm!(Tensor<D,T,N>);
tensor_norm!(View<'a, D, T, N>, 'a);
tensor_norm!(ViewMut<'a, D, T, N>, 'a);
impl<D: Domain, T: DType, const N: usize> Calculation<Tensor<D, T, N>, &mut Tensor<D, T, N>> {
    /// Divide this tensor by its Frobenius norm atomically.
    pub fn frobenius_normalization(self) -> Result<Self> {
        let _placement = self.enter(Route::Reduction("frobenius_normalization"))?;
        update("frobenius_normalization", self.slot.writable(), 0)?;
        Ok(self)
    }
}
impl<D: Domain, T: DType, const N: usize>
    Calculation<ViewMut<'_, D, T, N>, &mut ViewMut<'_, D, T, N>>
{
    /// Divide the selected entries by their Frobenius norm.
    pub fn frobenius_normalization(self) -> Result<Self> {
        let _placement = self.enter(Route::Reduction("frobenius_normalization"))?;
        update("frobenius_normalization", self.slot.writable(), 0)?;
        Ok(self)
    }
}

macro_rules! object_norm {
    ($obj:ident,$n:literal,$norm:ident,$normalize:ident) => {
        impl<D: Domain, T: DType, B: TensorSource<D, T, $n>, S: Independent<$obj<D, T, B>>>
            Calculation<$obj<D, T, B>, S>
        {
            /// Euclidean vector norm or Frobenius matrix norm.
            pub fn $norm(self) -> Result<Output<Scalar<Real, T>>> {
                let _placement = self.enter(Route::Reduction(stringify!($norm)))?;
                single(stringify!($norm), self.slot.get().as_tensor())
            }
            /// Produce a unit-norm object with the original axes and dtype.
            pub fn $normalize(self) -> Result<Output<$obj<D, T>>> {
                let _placement = self.enter(Route::Reduction(stringify!($normalize)))?;
                let x = self.slot.get();
                Ok(Output::ready(x.replacing(independent(
                    stringify!($normalize),
                    x.as_tensor(),
                    0,
                    S::SAME,
                )?)))
            }
        }
        #[allow(
            private_bounds,
            reason = "only owners and exclusive views can accept updates"
        )]
        impl<D: Domain, T: DType, B: Writable<D, T, $n>>
            Calculation<$obj<D, T, B>, &mut $obj<D, T, B>>
        {
            /// Normalize the receiver atomically and recheck active declarations.
            pub fn $normalize(self) -> Result<Self> {
                let _placement = self.enter(Route::Reduction(stringify!($normalize)))?;
                update(stringify!($normalize), self.slot.data.writable(), 0)?;
                self.slot.refresh();
                Ok(self)
            }
        }
    };
}
object_norm!(Vector, 1, euclidean_norm, euclidean_normalization);
object_norm!(Matrix, 2, frobenius_norm, frobenius_normalization);
type MemberNorms<T, const L: usize> = Output<Family<Scalar<Real, T>, L>>;
impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>, S: Independent<Family<M, N, B>>>
    Calculation<Family<M, N, B>, S>
{
    /// Compute the Euclidean norm of each member’s entries, retaining the membership axes.
    /// For matrix members this is the Frobenius norm.
    pub fn memberwise_l2_norm<const L: usize>(self) -> Result<MemberNorms<M::T, L>> {
        let _placement = self.enter(Route::Reduction("memberwise_l2_norm"))?;
        let v = self.slot.get().as_tensor();
        let members = N - M::ROLES.len();
        if L != members {
            return Err(mismatch("one norm for each member"));
        }
        run(
            "memberwise_l2_norm",
            Some(v.storage.id.observe()),
            M::T::NAME,
            length(&v.plan.axes)?,
            || {
                let storage = member_norms(&v, members)?;
                let axes = std::array::from_fn(|i| v.plan.axes[i].clone());
                Ok(Output::ready(Family::wrap(Tensor {
                    storage,
                    axes,
                    lineage: None,
                })))
            },
        )
    }
    /// Divide each member by the L2 norm of its own entries.
    pub fn memberwise_l2_normalization(self) -> Result<Output<Family<M, N>>> {
        let _placement = self.enter(Route::Reduction("memberwise_l2_normalization"))?;
        independent(
            "memberwise_l2_normalization",
            self.slot.get().as_tensor(),
            N - M::ROLES.len(),
            S::SAME,
        )
        .map(Family::wrap)
        .map(Output::ready)
    }
}
#[allow(
    private_bounds,
    reason = "only owners and exclusive views can accept updates"
)]
impl<M: MemberType, const N: usize, B: Writable<M::D, M::T, N>>
    Calculation<Family<M, N, B>, &mut Family<M, N, B>>
{
    /// Validate all member norms before committing the first update.
    pub fn memberwise_l2_normalization(self) -> Result<Self> {
        let _placement = self.enter(Route::Reduction("memberwise_l2_normalization"))?;
        update(
            "memberwise_l2_normalization",
            self.slot.data.writable(),
            N - M::ROLES.len(),
        )?;
        Ok(self)
    }
}
