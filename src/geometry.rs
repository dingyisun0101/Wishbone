//! Three-component products and diagonals use the receiver's mathematical order.
//! A member kernel is shared by standalone objects and indexed families.
use crate::accelerator::Route;
mod pairs;
use crate::{
    Calculation, DType, Domain, Family, Matrix, Pairing, Result, Scalar, Storage, Tensor,
    TensorSource, Vector, View, cpu,
    destination::{Independent, Output},
    dtype::Op,
    family_math::Membership,
    index::{coords, length, mismatch},
    runtime::{Owner, run},
    tensor::Alignment,
    view::Writable,
    view::commit_allocated,
};
pub use pairs::{Distance, PairInfo, PairIter, UnorderedPairs};

fn diagonal<D: Domain, T: DType, const N: usize, const L: usize>(
    v: View<'_, D, T, N>,
    pairing: Pairing,
) -> Result<Tensor<D, T, L>> {
    let axes = &v.plan.axes;
    run(
        "diagonal",
        Some(v.storage.id.observe()),
        T::NAME,
        length(axes)?,
        || {
            if L != N - 1 {
                return Err(mismatch("a diagonal removes one axis"));
            }
            let rows = [axes[N - 2].clone()];
            let cols = [axes[N - 1].clone()];
            let pairs = Alignment::new(&rows, &cols, pairing)?;
            let width = rows[0].len;
            let axes = std::array::from_fn(|i| axes[i].clone());
            #[cfg(feature = "cuda")]
            if crate::accelerator::required() {
                use crate::accelerator as gpu;
                let n = length(&axes)?;
                let data = gpu::operand(&v, pairs.direct, length(&v.plan.axes)?, |i| {
                    i / width * width + pairs.offset(&rows, &cols, i % width)
                })?;
                let values = gpu::retained(
                    gpu::Op::Diagonal,
                    [width, width, 1, length(&axes[..N - 2])?],
                    &data.data,
                    &[],
                    n,
                    [data.key, None],
                )?;
                return Ok(Tensor {
                    axes,
                    lineage: None,
                    storage: Storage::allocated(Owner::fresh(), values),
                });
            }
            let values = cpu::generate(length(&axes)?, 1, |i| {
                let col = pairs.offset(&rows, &cols, i % width);
                Ok(v.get(i * width + col))
            })?;
            Ok(Tensor {
                axes,
                lineage: None,
                storage: Storage::dense(Owner::fresh(), values)?,
            })
        },
    )
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 2>, S: Independent<Matrix<D, T, B>>>
    Calculation<Matrix<D, T, B>, S>
{
    /// Return the paired diagonal in row order, matching columns by identity.
    pub fn diagonal(self, pairing: Pairing) -> Result<Output<Vector<D, T>>> {
        let _placement = self.enter(Route::Structural("diagonal"))?;
        diagonal(self.slot.get().as_tensor(), pairing)
            .map(Vector::wrap)
            .map(Output::ready)
    }
}
impl<
    D: Domain,
    T: DType,
    const N: usize,
    B: TensorSource<D, T, N>,
    S: Independent<Family<Matrix<D, T>, N, B>>,
> Calculation<Family<Matrix<D, T>, N, B>, S>
{
    /// Extract one diagonal vector per matrix.
    pub fn diagonal<const L: usize>(
        self,
        pairing: Pairing,
    ) -> Result<Output<Family<Vector<D, T>, L>>> {
        let _placement = self.enter(Route::Structural("diagonal"))?;
        diagonal(self.slot.get().as_tensor(), pairing)
            .map(Family::wrap)
            .map(Output::ready)
    }
}

fn cross<D: Domain, T: DType, const N: usize, const K: usize>(
    a: &View<'_, D, T, N>,
    b: View<'_, D, T, K>,
    pairing: Pairing,
) -> Result<crate::memory::Allocation<Scalar<D, T>>> {
    let x = &a.plan.axes;
    let y = &b.plan.axes;
    let left = [x[N - 1].clone()];
    let right = [y[K - 1].clone()];
    if left[0].len != 3 {
        return Err(mismatch("cross product requires three components"));
    }
    let members = Membership::new(&x[..N - 1], &y[..K - 1])?;
    let pairs = Alignment::new(&left, &right, pairing)?;
    let positions: [usize; 3] = std::array::from_fn(|i| pairs.offset(&left, &right, i));
    #[cfg(feature = "cuda")]
    if crate::accelerator::required() {
        use crate::accelerator as gpu;
        let n = length(x)?;
        let rhs = gpu::operand(&b, members.direct(N - 1) && pairs.direct, n, |i| {
            3 * members.offset(i / 3) + positions[i % 3]
        })?;
        return gpu::retained(
            gpu::Op::Cross,
            [n / 3, 3, 1, 1],
            &gpu::values(a)?,
            &rhs.data,
            n,
            [gpu::key(a), rhs.key],
        )
        .map_err(|e| gpu::result_position(e, &[], x));
    }
    if pairs.direct
        && members.direct(N - 1)
        && let (Some(lhs), Some(rhs)) = (a.dense(), b.dense())
        && let Some(result) = cpu::products::cross(lhs, rhs)?
    {
        return crate::memory::Allocation::from_vec(result);
    }
    cpu::generate(length(x)?, 2, |i| {
        let m = i / 3;
        let j = (i + 1) % 3;
        let k = (i + 2) % 3;
        let n = members.offset(m);
        let term = |p: usize, q: usize| {
            a.get(3 * m + p)
                .binary(Op::Multiply, b.get(3 * n + positions[q]))
        };
        term(j, k)
            .and_then(|u| u.binary(Op::Subtract, term(k, j)?))
            .map_err(|e| e.at(coords(x, i).to_vec()))
    })
    .and_then(crate::memory::Allocation::from_vec)
}
fn new_cross<D: Domain, T: DType, const N: usize, const K: usize>(
    a: View<'_, D, T, N>,
    b: View<'_, D, T, K>,
    p: Pairing,
    same: bool,
) -> Result<Tensor<D, T, N>> {
    run(
        "cross_product",
        Some(a.storage.id.observe()),
        T::NAME,
        length(&a.plan.axes)?,
        || {
            let id = if same {
                a.storage.id.clone()
            } else {
                Owner::fresh()
            };
            let storage = Storage::allocated(id, cross(&a, b, p)?);
            Ok(Tensor {
                storage,
                lineage: a.plan.lineage(),
                axes: a.plan.axes,
            })
        },
    )
}
fn update_cross<D: Domain, T: DType, const N: usize, const K: usize>(
    a: crate::ViewMut<'_, D, T, N>,
    b: View<'_, D, T, K>,
    p: Pairing,
) -> Result<()> {
    run(
        "cross_product",
        Some(a.storage.id.observe()),
        T::NAME,
        length(&a.plan.axes)?,
        || {
            let values = cross(&a.as_view(), b, p)?;
            commit_allocated(a.storage, &a.plan, values)
        },
    )
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>, S: Independent<Vector<D, T, B>>>
    Calculation<Vector<D, T, B>, S>
{
    /// Right-handed cross product in receiver order, bilinear without conjugation.
    pub fn cross_product(
        self,
        rhs: &Vector<D, T, impl TensorSource<D, T, 1>>,
        p: Pairing,
    ) -> Result<Output<Vector<D, T>>> {
        let _placement = self.enter(Route::Algebra("cross_product"))?;
        new_cross(self.slot.get().as_tensor(), rhs.as_tensor(), p, S::SAME)
            .map(Vector::wrap)
            .map(Output::ready)
    }
}
#[allow(
    private_bounds,
    reason = "only owners and exclusive views can accept updates"
)]
impl<D: Domain, T: DType, B: Writable<D, T, 1>> Calculation<Vector<D, T, B>, &mut Vector<D, T, B>> {
    /// Replace the vector by its right-handed cross product with the argument.
    pub fn cross_product(
        self,
        rhs: &Vector<D, T, impl TensorSource<D, T, 1>>,
        p: Pairing,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("cross_product"))?;
        update_cross(self.slot.data.writable(), rhs.as_tensor(), p)?;
        Ok(self)
    }
}
impl<
    D: Domain,
    T: DType,
    const N: usize,
    B: TensorSource<D, T, N>,
    S: Independent<Family<Vector<D, T>, N, B>>,
> Calculation<Family<Vector<D, T>, N, B>, S>
{
    /// Take one right-handed cross product for each matched member.
    pub fn cross_product<const K: usize>(
        self,
        rhs: &Family<Vector<D, T>, K, impl TensorSource<D, T, K>>,
        p: Pairing,
    ) -> Result<Output<Family<Vector<D, T>, N>>> {
        let _placement = self.enter(Route::Algebra("cross_product"))?;
        new_cross(self.slot.get().as_tensor(), rhs.as_tensor(), p, S::SAME)
            .map(Family::wrap)
            .map(Output::ready)
    }
}
#[allow(
    private_bounds,
    reason = "only owners and exclusive views can accept updates"
)]
impl<D: Domain, T: DType, const N: usize, B: Writable<D, T, N>>
    Calculation<Family<Vector<D, T>, N, B>, &mut Family<Vector<D, T>, N, B>>
{
    /// Check all cross products before replacing any member.
    pub fn cross_product<const K: usize>(
        self,
        rhs: &Family<Vector<D, T>, K, impl TensorSource<D, T, K>>,
        p: Pairing,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("cross_product"))?;
        update_cross(self.slot.data.writable(), rhs.as_tensor(), p)?;
        Ok(self)
    }
}
