//! Family kernels match membership axes once, outside the member arithmetic.
//! The receiver fixes their order. Missing argument axes share the same member.
use crate::accelerator::Route;
use crate::{
    Axis, Calculation, Conjugation, DType, Domain, Family, InnerProduct, Matrix, Pairing, Reason,
    Result, Scalar, Tensor, TensorSource, Transpose, Vector, View,
    destination::{Independent, Output},
    dtype::Op,
    family::MemberType,
    index::{coords, length, mismatch, problem},
    runtime::run,
    tensor::{Alignment, FreeIndices},
};

/// Strides name the receiver axis from which each argument coordinate is obtained.
type MemberAxis = (usize, usize, Option<std::sync::Arc<[usize]>>);
pub(crate) struct Membership(Vec<MemberAxis>);
impl Membership {
    pub(crate) fn placement(receiver: &[Axis], argument: &[Axis]) -> Result<Vec<usize>> {
        if argument.len() > receiver.len() {
            return Err(mismatch("extra argument membership axes"));
        }
        let mut used = vec![false; receiver.len()];
        let mut terms = Vec::with_capacity(argument.len());
        for (i, axis) in argument.iter().enumerate() {
            let j = if argument.len() == receiver.len() && axis.set_id().is_none() {
                i
            } else {
                let mut choices = receiver
                    .iter()
                    .enumerate()
                    .filter(|(_, a)| a.set_id().is_some() && a.set_id() == axis.set_id());
                let (j, _) = choices
                    .next()
                    .ok_or_else(|| problem(Reason::Missing, "unmatched membership axis"))?;
                if choices.next().is_some() {
                    return Err(problem(Reason::Duplicate, "ambiguous membership axis"));
                }
                j
            };
            if used[j] {
                return Err(problem(Reason::Duplicate, "two arguments matched one axis"));
            }
            used[j] = true;
            terms.push(j);
        }
        Ok(terms)
    }
    pub(crate) fn new(receiver: &[Axis], argument: &[Axis]) -> Result<Self> {
        let placement = Self::placement(receiver, argument)?;
        let mut terms = Vec::with_capacity(placement.len());
        for (j, axis) in placement.into_iter().zip(argument) {
            terms.push((
                length(&receiver[j + 1..])?,
                axis.len,
                receiver[j].shared_pair(axis)?,
            ));
        }
        Ok(Self(terms))
    }
    /// True when the argument contains exactly one member per receiver
    /// member in the same logical order. Missing axes imply broadcasting.
    pub(crate) fn direct(&self, rank: usize) -> bool {
        let mut step = 1;
        self.0.len() == rank
            && self.0.iter().rev().all(|(stride, n, map)| {
                let direct = *stride == step && map.is_none();
                step = step.saturating_mul(*n);
                direct
            })
    }
    pub(crate) fn offset(&self, member: usize) -> usize {
        self.0.iter().fold(0, |p, (stride, n, map)| {
            let i = member / stride % n;
            p * n + map.as_ref().map_or(i, |m| m[i])
        })
    }
}
fn assembled<M: MemberType, const L: usize>(
    members: &[Axis],
    components: &[Axis],
    values: crate::memory::Allocation<Scalar<M::D, M::T>>,
) -> Result<Family<M, L>> {
    if members.is_empty() || components.len() != M::ROLES.len() {
        return Err(mismatch("family result order"));
    }
    let mut axes = members.to_vec();
    axes.extend_from_slice(components);
    Ok(Family::wrap(Tensor::from_storage(
        axes,
        crate::Storage::allocated(crate::runtime::Owner::fresh(), values),
    )?))
}
/// Produce only the requested result, with the free member axes trailing the family axes.
fn collect<M: MemberType, const L: usize>(
    members: &[Axis],
    components: &[Axis],
    entry: impl Fn(usize, usize) -> Result<Scalar<M::D, M::T>> + Sync,
) -> Result<Family<M, L>> {
    if members.is_empty()
        || members.len() + components.len() != L
        || components.len() != M::ROLES.len()
    {
        return Err(mismatch("family result order"));
    }
    let mut axes = members.to_vec();
    axes.extend_from_slice(components);
    let shape: [Axis; L] = axes.try_into().expect("checked order");
    let n = length(&shape)?;
    let width = length(components)?;
    let values = crate::cpu::generate(n, 1, |i| {
        entry(i / width, i % width).map_err(|e| e.at(coords(&shape, i).to_vec()))
    })?;
    Ok(Family::wrap(Tensor::assemble(shape.into(), values)?))
}
impl<
    D: Domain,
    T: DType,
    const N: usize,
    B: TensorSource<D, T, N>,
    S: Independent<Family<Vector<D, T>, N, B>>,
> Calculation<Family<Vector<D, T>, N, B>, S>
{
    /// One scalar per member. Complex values require the conjugated side explicitly.
    pub fn inner_product<const K: usize, const L: usize>(
        self,
        rhs: &Family<Vector<D, T>, K, impl TensorSource<D, T, K>>,
        pairing: Pairing,
        convention: InnerProduct,
    ) -> Result<Output<Family<Scalar<D, T>, L>>> {
        let _placement = self.enter(Route::Reduction("inner_product"))?;
        let a = self.slot.get().as_tensor();
        let b = rhs.as_tensor();
        run(
            "inner_product",
            Some(a.storage.id.observe()),
            T::NAME,
            length(&a.plan.axes)?,
            || {
                if (D::COUNT == 1) != (convention == InnerProduct::EUCLIDEAN) {
                    return Err(crate::Error::new(
                        "inner_product",
                        crate::Category::Constraint,
                        Reason::Mismatch,
                        "inner product convention and domain disagree",
                    ));
                }
                let members = &a.plan.axes[..N - 1];
                let align = Membership::new(members, &b.plan.axes[..K - 1])?;
                let left = [a.plan.axes[N - 1].clone()];
                let right = [b.plan.axes[K - 1].clone()];
                let axes = Alignment::new(&left, &right, pairing)?;
                let n = left[0].len;
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    use crate::accelerator as gpu;
                    let batch = length(members)?;
                    let y = gpu::operand(
                        &b,
                        align.direct(members.len()) && axes.direct,
                        length(&a.plan.axes)?,
                        |i| align.offset(i / n) * n + axes.offset(&left, &right, i % n),
                    )?;
                    let values = gpu::retained(
                        gpu::inner(convention),
                        [batch, n, 1, 1],
                        &gpu::values(&a)?,
                        &y.data,
                        batch,
                        [gpu::key(&a), y.key],
                    )
                    .map_err(|e| gpu::result_position(e, members, &[]))?;
                    return assembled(members, &[], values).map(Output::ready);
                }
                if D::COUNT == 1
                    && axes.direct
                    && align.direct(members.len())
                    && let (Some(x), Some(y)) = (a.dense(), b.dense())
                    && let Some(values) =
                        crate::cpu::products::apply(y, x, false, [length(members)?, 1, n])?
                {
                    return assembled(members, &[], crate::memory::Allocation::from_vec(values)?)
                        .map(Output::ready);
                }
                collect(members, &[], |m, _| {
                    let other = align.offset(m);
                    let mut sum = Scalar::zero();
                    for i in 0..n {
                        let mut x = a.get(m * n + i);
                        let mut y = b.get(other * n + axes.offset(&left, &right, i));
                        if convention == InnerProduct::LEFT {
                            x = x.conjugate()?;
                        }
                        if convention == InnerProduct::RIGHT {
                            y = y.conjugate()?;
                        }
                        sum = sum.binary(Op::Add, x.binary(Op::Multiply, y)?)?;
                    }
                    Ok(sum)
                })
                .map(Output::ready)
            },
        )
    }
    /// Form one row-by-column product per matching pair of vectors.
    pub fn outer_product<const K: usize, const L: usize>(
        self,
        rhs: &Family<Vector<D, T>, K, impl TensorSource<D, T, K>>,
        conjugation: Conjugation,
    ) -> Result<Output<Family<Matrix<D, T>, L>>> {
        let _placement = self.enter(Route::Algebra("outer_product"))?;
        let a = self.slot.get().as_tensor();
        let b = rhs.as_tensor();
        run(
            "outer_product",
            Some(a.storage.id.observe()),
            T::NAME,
            length(&a.plan.axes)?,
            || {
                let members = &a.plan.axes[..N - 1];
                let align = Membership::new(members, &b.plan.axes[..K - 1])?;
                let axes = [a.plan.axes[N - 1].clone(), b.plan.axes[K - 1].clone()];
                let (rows, cols) = (axes[0].len, axes[1].len);
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    use crate::accelerator as gpu;
                    let batch = length(members)?;
                    let width = batch
                        .checked_mul(cols)
                        .ok_or_else(|| crate::Error::capacity("outer_product"))?;
                    let n = width
                        .checked_mul(rows)
                        .ok_or_else(|| crate::Error::capacity("outer_product"))?;
                    let y = gpu::operand(&b, align.direct(members.len()), width, |i| {
                        align.offset(i / cols) * cols + i % cols
                    })?;
                    let values = gpu::retained(
                        gpu::outer(conjugation),
                        [rows, 1, cols, batch],
                        &gpu::values(&a)?,
                        &y.data,
                        n,
                        [gpu::key(&a), y.key],
                    )
                    .map_err(|e| gpu::result_position(e, members, &axes))?;
                    return assembled(members, &axes, values).map(Output::ready);
                }
                collect(members, &axes, |m, k| {
                    let mut x = a.get(m * rows + k / cols);
                    let mut y = b.get(align.offset(m) * cols + k % cols);
                    if conjugation == Conjugation::LEFT {
                        x = x.conjugate()?;
                    }
                    if conjugation == Conjugation::RIGHT {
                        y = y.conjugate()?;
                    }
                    x.binary(Op::Multiply, y)
                })
                .map(Output::ready)
            },
        )
    }
}
/// A matrix member acts on a vector or another matrix.
pub trait Factor: MemberType {}
impl<D: Domain, T: DType> Factor for Vector<D, T> {}
impl<D: Domain, T: DType> Factor for Matrix<D, T> {}

fn products<
    D: Domain,
    T: DType,
    F: Factor<D = D, T = T>,
    const N: usize,
    const K: usize,
    const L: usize,
>(
    a: View<'_, D, T, N>,
    b: View<'_, D, T, K>,
    pairing: Pairing,
    same: bool,
) -> Result<Family<F, L>> {
    run(
        "matrix_multiplication",
        Some(a.storage.id.observe()),
        T::NAME,
        length(&a.plan.axes)?,
        || {
            let members = &a.plan.axes[..N - 2];
            let j = K - F::ROLES.len();
            let align = Membership::new(members, &b.plan.axes[..j])?;
            let left = [a.plan.axes[N - 1].clone()];
            let right = [b.plan.axes[j].clone()];
            let paired = Alignment::new(&left, &right, pairing)?;
            let mut axes = vec![a.plan.axes[N - 2].clone()];
            axes.extend_from_slice(&b.plan.axes[j + 1..]);
            if same && axes != a.plan.axes[N - 2..] {
                return Err(mismatch("matrix product changes member axes"));
            }
            let (rows, n, cols) = (axes[0].len, left[0].len, length(&axes[1..])?);
            #[cfg(feature = "cuda")]
            if crate::accelerator::required()
                || (paired.direct
                    && align.direct(members.len())
                    && crate::accelerator::prefer(
                        crate::accelerator::Op::Product,
                        &a,
                        &b,
                        [rows, n, cols, length(members)?],
                    ))
            {
                use crate::accelerator as gpu;
                let batch = length(members)?;
                let width = batch
                    .checked_mul(cols)
                    .ok_or_else(|| crate::Error::capacity("matrix_multiplication"))?;
                let count = width
                    .checked_mul(rows)
                    .ok_or_else(|| crate::Error::capacity("matrix_multiplication"))?;
                let rhs_len = width
                    .checked_mul(n)
                    .ok_or_else(|| crate::Error::capacity("matrix_multiplication"))?;
                let y = gpu::operand(
                    &b,
                    align.direct(members.len()) && paired.direct,
                    rhs_len,
                    |i| {
                        let c = i % cols;
                        let other = align.offset(i / cols / n);
                        (other * n + paired.offset(&left, &right, i / cols % n)) * cols + c
                    },
                )?;
                let values = gpu::retained(
                    gpu::Op::Product,
                    [rows, n, cols, batch],
                    &gpu::values(&a)?,
                    &y.data,
                    count,
                    [gpu::key(&a), y.key],
                )
                .map_err(|e| gpu::result_position(e, members, &axes))?;
                return assembled(members, &axes, values);
            }
            if (cols > 1 || !align.direct(members.len()))
                && paired.direct
                && T::NATIVE_FLOAT
                && let (Some(x), Some(y)) = (a.dense(), b.dense())
            {
                let direct = align.direct(members.len());
                if let Some(values) =
                    crate::cpu::batch::product(x, y, [length(members)?, rows, n, cols], |p| {
                        if direct { p } else { align.offset(p) }
                    })?
                {
                    return assembled(members, &axes, crate::memory::Allocation::from_vec(values)?);
                }
            }
            if cols == 1
                && paired.direct
                && align.direct(members.len())
                && let (Some(x), Some(y)) = (a.dense(), b.dense())
                && let Some(values) =
                    crate::cpu::products::apply(y, x, false, [length(members)?, rows, n])?
            {
                return assembled(members, &axes, crate::memory::Allocation::from_vec(values)?);
            }
            collect(members, &axes, |m, k| {
                let other = align.offset(m);
                let mut sum = Scalar::zero();
                for p in 0..n {
                    let x = a.get((m * rows + k / cols) * n + p);
                    let y = b.get((other * n + paired.offset(&left, &right, p)) * cols + k % cols);
                    sum = sum.binary(Op::Add, x.binary(Op::Multiply, y)?)?;
                }
                Ok(sum)
            })
        },
    )
}
impl<
    D: Domain,
    T: DType,
    const N: usize,
    B: TensorSource<D, T, N>,
    S: Independent<Family<Matrix<D, T>, N, B>>,
> Calculation<Family<Matrix<D, T>, N, B>, S>
{
    /// Multiply corresponding members, sharing a lower-order argument by identity.
    pub fn matrix_multiplication<F: Factor<D = D, T = T>, const K: usize, const L: usize>(
        self,
        rhs: &Family<F, K, impl TensorSource<D, T, K>>,
        pairing: Pairing,
    ) -> Result<Output<Family<F, L>>> {
        let _placement = self.enter(Route::Algebra("matrix_multiplication"))?;
        products(self.slot.get().as_tensor(), rhs.as_tensor(), pairing, false).map(Output::ready)
    }
    /// Take each trace in the requested row-to-column correspondence.
    pub fn trace<const L: usize>(
        self,
        pairing: Pairing,
    ) -> Result<Output<Family<Scalar<D, T>, L>>> {
        let _placement = self.enter(Route::Reduction("trace"))?;
        let v = self.slot.get().as_tensor();
        run(
            "trace",
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || {
                if L + 2 != N {
                    return Err(mismatch("matrix trace result order"));
                }
                let result: Tensor<D, T, L> = crate::contraction::trace(&v, (N - 1, N), pairing)?;
                Ok(Output::ready(Family::wrap(result)))
            },
        )
    }
    /// Exchange the two member axes, optionally conjugating every value.
    pub fn transpose(self, mode: Transpose) -> Result<Output<Family<Matrix<D, T>, N>>> {
        let _placement = self.enter(Route::Structural("transpose"))?;
        let v = self.slot.get().as_tensor();
        let rows = v.plan.axes[N - 2].clone();
        let cols = v.plan.axes[N - 1].clone();
        run(
            "transpose",
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || {
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    return assembled(
                        &v.plan.axes[..N - 2],
                        &[cols, rows],
                        crate::accelerator::transpose(&v, mode)?,
                    )
                    .map(Output::ready);
                }
                if let Some(values) = crate::cpu::transpose::dense(&v, mode)? {
                    return assembled(&v.plan.axes[..N - 2], &[cols, rows], values)
                        .map(Output::ready);
                }
                collect(
                    &v.plan.axes[..N - 2],
                    &[cols.clone(), rows.clone()],
                    |m, k| {
                        let x = v.get((m * rows.len + k % rows.len) * cols.len + k / rows.len);
                        if mode == Transpose::CONJUGATE {
                            x.conjugate()
                        } else {
                            Ok(x)
                        }
                    },
                )
                .map(Output::ready)
            },
        )
    }
    /// Evaluate determinants independently in the declared component dtype.
    pub fn determinant<const L: usize>(self) -> Result<Output<Family<Scalar<D, T>, L>>> {
        let _placement = self.enter(Route::Algebra("determinant"))?;
        let v = self.slot.get().as_tensor();
        run(
            "determinant",
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || {
                let n = v.plan.axes[N - 2].len;
                if n != v.plan.axes[N - 1].len {
                    return Err(mismatch("determinant requires square matrices"));
                }
                #[cfg(feature = "cuda")]
                if crate::accelerator::required() {
                    return assembled(
                        &v.plan.axes[..N - 2],
                        &[],
                        crate::determinant::device(&v, n)?,
                    )
                    .map(Output::ready);
                }
                collect(&v.plan.axes[..N - 2], &[], |m, _| {
                    crate::determinant::evaluate(n, |k| v.get(m * n * n + k))
                })
                .map(Output::ready)
            },
        )
    }
}
impl<D: Domain, T: DType, const N: usize>
    Calculation<Family<Matrix<D, T>, N>, &mut Family<Matrix<D, T>, N>>
{
    /// Commit a family of products only when every free axis is preserved.
    pub fn matrix_multiplication<const K: usize>(
        self,
        rhs: &Family<Matrix<D, T>, K, impl TensorSource<D, T, K>>,
        pairing: Pairing,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("matrix_multiplication"))?;
        let f = &mut *self.slot;
        let mut result: Family<Matrix<D, T>, N> =
            products(f.as_tensor(), rhs.as_tensor(), pairing, true)?;
        result.data.storage.id = f.data.storage.id.clone();
        f.data = result.data;
        Ok(self)
    }
}
impl<D: Domain, T: DType, const N: usize>
    Calculation<
        Family<Matrix<D, T>, N, crate::ViewMut<'_, D, T, N>>,
        &mut Family<Matrix<D, T>, N, crate::ViewMut<'_, D, T, N>>,
    >
{
    /// Multiply selected matrices only after checking every member and free axis.
    pub fn matrix_multiplication<const K: usize>(
        self,
        rhs: &Family<Matrix<D, T>, K, impl TensorSource<D, T, K>>,
        pairing: Pairing,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("matrix_multiplication"))?;
        let result: Family<Matrix<D, T>, N> =
            products(self.slot.as_tensor(), rhs.as_tensor(), pairing, true)?;
        let v = &mut self.slot.data;
        crate::view::commit(
            v.storage,
            result
                .data
                .storage
                .iter()
                .enumerate()
                .map(|(i, x)| (v.plan.resolve(i), x)),
        )?;
        Ok(self)
    }
}
