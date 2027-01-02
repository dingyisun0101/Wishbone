//! Joint sampling binds axes once, before generating any destination entry.
use super::{
    engine::Words,
    finite::{Source, integer, order},
    laws::Prepared,
    *,
};
use crate::{
    index::{length, mismatch},
    *,
};
use num_bigint::BigUint;
#[derive(Clone)]
pub(super) struct Context<'a> {
    pub(super) axes: &'a [Axis],
    pub(super) n: usize,
    pub(super) prefix: &'a Prefix,
    pub(super) origin: &'a [usize],
    pub(super) split: Option<(u64, u64)>,
    pub(super) direct: bool,
    pub(super) path: Vec<u64>,
}
fn positions(axes: &[Axis], mut p: usize) -> Vec<usize> {
    let mut c = vec![1; axes.len()];
    for (i, a) in axes.iter().enumerate().rev() {
        c[i] += p % a.len;
        p /= a.len
    }
    c
}
impl Context<'_> {
    // Group draws happen while preparing a law. Give them the same nested
    // domain separation as the per-entry draws made during evaluation.
    fn child(&self, domain: u64) -> Self {
        let mut child = self.clone();
        child.path.push(domain);
        child
    }
    fn group(&self, rank: usize, i: usize) -> Result<Words> {
        if self.direct {
            return Err(invalid("joint laws require general coordinates"));
        }
        let axes = &self.axes[..rank];
        let a = self.prefix.address(axes, &positions(axes, i), self.origin);
        let mut w = self.prefix.words(std::array::from_fn(|i| {
            u32::from_le_bytes(a[i * 4..i * 4 + 4].try_into().unwrap())
        }));
        if let Some((seed, step)) = self.split {
            let read = |j: usize| u64::from_le_bytes(a[j..j + 8].try_into().unwrap());
            w.split(seed, step, read(0), Component(read(8), read(16), 0));
        }
        for &domain in &self.path {
            w = w.fork(domain);
        }
        Ok(w)
    }
    fn canonical(&self) -> Vec<usize> {
        let v: Vec<_> = self.axes.iter().map(order).collect();
        (0..self.n)
            .map(|p| {
                positions(self.axes, p)
                    .iter()
                    .enumerate()
                    .fold(0, |x, (i, &c)| x * self.axes[i].len + v[i][c - 1])
            })
            .collect()
    }
}
fn cpu<F>(host: F) -> Prepared<F> {
    Prepared {
        host,
        #[cfg(feature = "cuda")]
        device: None,
    }
}
/// Uniform permutation of all items.
pub struct Permutation<V>(pub V);
/// Exact multiset followed by a uniform permutation.
pub struct ExactComposition<V, C>(pub V, pub C);
/// Sequential weighted draws removing the full selected mass.
pub struct WithoutReplacement<V, W>(pub V, pub W);
fn shuffle(v: &mut [usize], w: &mut Words) -> Result<()> {
    for i in (1..v.len()).rev() {
        let j = w.bounded(i as u128)? as usize;
        v.swap(i, j)
    }
    Ok(())
}
fn placed<D: Domain, T: DType>(
    ctx: &Context<'_>,
    v: View<'_, D, T, 1>,
    indices: Vec<usize>,
) -> Result<Allocation<Scalar<D, T>>> {
    if ctx.n != indices.len() {
        return Err(mismatch("composition cardinality"));
    }
    let mut result = Allocation::output(ctx.n)?;
    for (i, p) in ctx.canonical().into_iter().zip(indices) {
        result[i] = v.get(p)
    }
    Ok(result)
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>> Law<D, T> for Permutation<&Vector<D, T, B>> {
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        let view = self.0.as_tensor();
        let mut indices = order(&view.plan.axes[0]);
        shuffle(&mut indices, &mut ctx.group(0, 0)?)?;
        let data = placed(&ctx, view, indices)?;
        Ok(cpu(move |w: &mut Words| Ok(data[w.offset])))
    }
}
impl<D: Domain, T: DType, C: DType, B: TensorSource<D, T, 1>, K: TensorSource<Real, C, 1>> Law<D, T>
    for ExactComposition<&Vector<D, T, B>, &Vector<Real, C, K>>
{
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        let view = self.0.as_tensor();
        let counts = self.1.as_tensor();
        let a = &view.plan.axes[0];
        let map = a.pair(&counts.plan.axes[0])?;
        let mut indices = crate::storage::buffer(ctx.n)?;
        for p in order(a) {
            let n = integer(counts.get(map.as_ref().map_or(p, |m| m[p])))?;
            if n > (ctx.n - indices.len()) as u128 {
                return Err(mismatch("composition exceeds destination"));
            }
            indices.extend(std::iter::repeat_n(p, n as usize))
        }
        shuffle(&mut indices, &mut ctx.group(0, 0)?)?;
        let data = placed(&ctx, view, indices)?;
        Ok(cpu(move |w: &mut Words| Ok(data[w.offset])))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>, W: Source> Law<D, T>
    for WithoutReplacement<&Vector<D, T, B>, W>
{
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        let view = self.0.as_tensor();
        let a = self.1.axis();
        let map = a.pair(&view.plan.axes[0])?;
        let mut masses = self.1.table()?;
        let mut total: BigUint = masses.iter().sum();
        if total == BigUint::ZERO || ctx.n > masses.iter().filter(|x| **x != BigUint::ZERO).count()
        {
            return Err(invalid("insufficient positive support"));
        }
        let mut w = ctx.group(0, 0)?;
        let mut indices = crate::storage::buffer(ctx.n)?;
        let order = order(&a);
        for _ in 0..ctx.n {
            let mut r = finite::below(&mut w, &total)?;
            for &p in &order {
                if r < masses[p] {
                    indices.push(map.as_ref().map_or(p, |m| m[p]));
                    total -= std::mem::take(&mut masses[p]);
                    break;
                }
                r -= &masses[p];
            }
        }
        let data = placed(&ctx, view, indices)?;
        Ok(cpu(move |w: &mut Words| Ok(data[w.offset])))
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1>> Law<D, T>
    for WithoutReplacement<&Vector<D, T, B>, finite::Equal>
{
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        let view = self.0.as_tensor();
        let mut indices = order(&view.plan.axes[0]);
        if ctx.n > indices.len() {
            return Err(invalid("insufficient support"));
        }
        let mut w = ctx.group(0, 0)?;
        for i in 0..ctx.n {
            let j = i + w.bounded((indices.len() - 1 - i) as u128)? as usize;
            indices.swap(i, j);
        }
        indices.truncate(ctx.n);
        let values = placed(&ctx, view, indices)?;
        Ok(cpu(move |w: &mut Words| Ok(values[w.offset])))
    }
}
/// Independent real and imaginary component laws.
pub struct Cartesian<A, B>(pub A, pub B);
impl<T: DType, A: Law<Real, T>, B: Law<Real, T>> Law<Complex, T> for Cartesian<A, B> {
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Complex, T>> + Sync>> {
        let re = self.0.prepare(ctx.child(1))?;
        let im = self.1.prepare(ctx.child(2))?;
        Ok(cpu(move |w: &mut Words| {
            Ok(Scalar {
                parts: [
                    (re.host)(&mut w.fork(1))?.parts[0],
                    (im.host)(&mut w.fork(2))?.parts[0],
                ],
            })
        }))
    }
}
/// Circular complex Gaussian with total squared dispersion.
pub struct CircularNormal<M, V>(pub M, pub Variance<V>);
/// Isotropic unit vectors along the final axis.
#[derive(Clone, Copy)]
pub struct UniformDirection;
/// A joint Gaussian with either an explicit factor or a covariance.
pub struct MultivariateNormal<M, P>(pub M, pub P);
/// Multiplying factor for independent standard normals.
pub struct Factor<M>(pub M);
/// Symmetric positive semidefinite covariance.
pub struct Covariance<M>(pub M);
/// A parameter varying along specified output axes.
pub struct Along<A, V>(pub A, pub V);

pub(super) enum BoundField<T: DType> {
    Constant(Scalar<Real, T>),
    Mapped {
        entries: Allocation<Scalar<Real, T>>,
        bindings: Vec<(usize, usize, Option<Vec<usize>>)>,
    },
}
impl<T: DType> BoundField<T> {
    #[cfg(feature = "cuda")]
    pub(super) fn constant(&self) -> Option<Scalar<Real, T>> {
        if let Self::Constant(x) = self {
            Some(*x)
        } else {
            None
        }
    }
    pub(super) fn get(&self, offset: usize) -> Scalar<Real, T> {
        match self {
            Self::Constant(v) => *v,
            Self::Mapped { entries, bindings } => {
                let i = bindings.iter().fold(0, |acc, (step, n, map)| {
                    let p = (offset / step) % n;
                    acc * n + map.as_ref().map_or(p, |m| m[p])
                });
                entries[i]
            }
        }
    }
}
pub(super) trait Field<T: DType> {
    fn bind(self, ctx: &Context<'_>, nonnegative: bool) -> Result<BoundField<T>>;
}
fn valid<T: DType>(x: Scalar<Real, T>, nonnegative: bool) -> Result<Scalar<Real, T>> {
    if !x.is_finite() || nonnegative && x.parts[0] < T::Word::default() {
        return Err(invalid("invalid parameter field"));
    }
    Ok(x)
}
impl<T: DType> Field<T> for Scalar<Real, T> {
    fn bind(self, _: &Context<'_>, positive: bool) -> Result<BoundField<T>> {
        Ok(BoundField::Constant(valid(self, positive)?))
    }
}
fn bind<T: DType, A: Into<AxisRef>, const N: usize>(
    ctx: &Context<'_>,
    names: [A; N],
    v: View<'_, Real, T, N>,
    positive: bool,
) -> Result<BoundField<T>> {
    let mut bindings = Vec::new();
    let mut seen = std::collections::HashSet::new();
    for (name, axis) in names.into_iter().zip(&v.plan.axes) {
        let k = name.into().find(ctx.axes)?;
        if !seen.insert(k) {
            return Err(mismatch("repeated parameter axis"));
        }
        bindings.push((
            length(&ctx.axes[k + 1..])?,
            axis.len,
            ctx.axes[k].pair(axis)?,
        ));
    }
    let mut entries = Allocation::output(length(&v.plan.axes)?)?;
    for (i, x) in entries.iter_mut().enumerate() {
        *x = valid(v.get(i), positive)?
    }
    Ok(BoundField::Mapped { entries, bindings })
}
impl<T: DType, A: Into<AxisRef>, B: TensorSource<Real, T, 1>> Field<T>
    for Along<A, &Vector<Real, T, B>>
{
    fn bind(self, ctx: &Context<'_>, positive: bool) -> Result<BoundField<T>> {
        bind(ctx, [self.0], self.1.as_tensor(), positive)
    }
}
impl<T: DType, A: Into<AxisRef>, B: TensorSource<Real, T, 2>> Field<T>
    for Along<[A; 2], &Matrix<Real, T, B>>
{
    fn bind(self, ctx: &Context<'_>, positive: bool) -> Result<BoundField<T>> {
        bind(ctx, self.0, self.1.as_tensor(), positive)
    }
}
impl<T: DType, A: Into<AxisRef>, const N: usize> Field<T> for Along<[A; N], &Tensor<Real, T, N>> {
    fn bind(self, ctx: &Context<'_>, positive: bool) -> Result<BoundField<T>> {
        bind(ctx, self.0, self.1.as_view(), positive)
    }
}
impl<T: DType> Law<Complex, T> for CircularNormal<Scalar<Complex, T>, Scalar<Real, T>> {
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Complex, T>> + Sync>> {
        let [a, b] = self.0.components();
        let v = valid(self.1.0, true)?;
        let sigma = match T::NAME {
            "F32" => u128::from(
                ((f64::from(f32::from_bits(T::bits(v.parts[0]) as u32)) * 0.5).sqrt() as f32)
                    .to_bits(),
            ),
            "F64" => {
                let x = f64::from_bits(T::bits(v.parts[0]) as u64);
                u128::from(
                    (if x < f64::MIN_POSITIVE * 2.0 {
                        x.sqrt() * std::f64::consts::FRAC_1_SQRT_2
                    } else {
                        (x * 0.5).sqrt()
                    })
                    .to_bits(),
                )
            }
            _ => return Err(invalid("floating components required")),
        };
        let s = StandardDeviation(Scalar::<Real, T> {
            parts: [T::decode(sigma)],
        });
        let joint = Cartesian(Normal(a, s), Normal(b, s)).prepare(ctx)?;
        Ok(joint)
    }
}
impl<T: DType> Law<Real, T> for UniformDirection {
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync>> {
        let axis = ctx
            .axes
            .last()
            .ok_or_else(|| mismatch("direction component axis"))?;
        if axis.len == 0 {
            return Err(mismatch("zero dimension"));
        }
        let normal = Normal(
            Scalar::<Real, T>::zero(),
            StandardDeviation(Scalar::<Real, T>::one()),
        )
        .prepare(ctx.clone())?;
        let mut data = Allocation::output(ctx.n)?;
        let ord = order(axis);
        for (i, v) in data.chunks_mut(axis.len).enumerate() {
            let mut w = ctx.group(ctx.axes.len() - 1, i)?;
            let mut norm = 0.0_f64;
            for &p in &ord {
                let x = (normal.host)(&mut w)?;
                let a = if T::NAME == "F64" {
                    f64::from_bits(T::bits(x.parts[0]) as u64)
                } else {
                    f64::from(f32::from_bits(T::bits(x.parts[0]) as u32))
                };
                norm = norm.hypot(a);
                v[p] = x;
            }
            if norm == 0. {
                return Err(invalid("zero normal vector"));
            }
            for x in v {
                let bits = T::bits(x.parts[0]);
                x.parts[0] = T::decode(if T::NAME == "F64" {
                    u128::from((f64::from_bits(bits as u64) / norm).to_bits())
                } else {
                    u128::from((f32::from_bits(bits as u32) / norm as f32).to_bits())
                });
            }
        }
        Ok(cpu(move |w: &mut Words| Ok(data[w.offset])))
    }
}

use crate::dtype::Op;
use num_rational::BigRational;
use num_traits::{Signed, ToPrimitive, Zero};
fn rational<T: DType>(x: Scalar<Real, T>) -> Result<BigRational> {
    let (n, e) = value_math::exact::<T>(x.parts[0])?;
    Ok(BigRational::new(
        n << e.max(0) as usize,
        num_bigint::BigInt::from(1) << (-e).max(0) as usize,
    ))
}
fn root<T: DType>(x: &BigRational) -> Result<Scalar<Real, T>> {
    if x.is_zero() {
        return Ok(Scalar::zero());
    }
    let shift = (x.numer().bits() as i64 - x.denom().bits() as i64).div_euclid(2);
    let normalized = BigRational::new(
        x.numer() << (-2 * shift).max(0) as usize,
        x.denom() << (2 * shift).max(0) as usize,
    );
    let v = normalized
        .to_f64()
        .ok_or_else(|| invalid("covariance precision"))?
        .sqrt()
        * 2f64.powi(shift as i32);
    let q = if T::NAME == "F64" {
        u128::from(v.to_bits())
    } else {
        u128::from((v as f32).to_bits())
    };
    let x = Scalar::<Real, T> {
        parts: [T::decode(q)],
    };
    if !x.is_finite() || x.is_zero_value() {
        return Err(invalid("covariance factor unrepresentable"));
    }
    Ok(x)
}
// Exact elimination detects negative directions and singular pivots without
// an arbitrary tolerance. Only the final factor entries are rounded.
fn factor<T: DType>(v: &mut [Scalar<Real, T>], n: usize) -> Result<()> {
    let mut a = v
        .iter()
        .copied()
        .map(rational)
        .collect::<Result<Vec<_>>>()?;
    for i in 0..n {
        for j in 0..i {
            if a[i * n + j] != a[j * n + i] {
                return Err(invalid("asymmetric covariance"));
            }
        }
    }
    v.fill(Scalar::zero());
    for k in 0..n {
        let d = a[k * n + k].clone();
        if d.is_negative() {
            return Err(invalid("negative covariance direction"));
        }
        if d.is_zero() {
            if (k + 1..n).any(|i| !a[i * n + k].is_zero()) {
                return Err(invalid("nonzero row at zero variance"));
            }
            continue;
        }
        for i in k..n {
            let x = &a[i * n + k];
            let y = root::<T>(&(x * x / &d))?;
            v[i * n + k] = if x.is_negative() { y.negated()? } else { y };
        }
        for i in k + 1..n {
            for j in k + 1..=i {
                let diff = &a[i * n + k] * &a[j * n + k] / &d;
                a[i * n + j] -= diff;
            }
        }
    }
    Ok(())
}
fn multivariate<T: DType>(
    ctx: &Context<'_>,
    mean: View<'_, Real, T, 1>,
    mat: View<'_, Real, T, 2>,
    cov: bool,
) -> Result<Allocation<Scalar<Real, T>>> {
    let axis = ctx
        .axes
        .last()
        .ok_or_else(|| mismatch("missing component axis"))?;
    if axis.len == 0 || !T::NATIVE_FLOAT {
        return Err(invalid(
            "positive dimension and native floating dtype required",
        ));
    }
    let rows = order(axis);
    let aligned = |other: &Axis| -> Result<Vec<usize>> {
        let map = axis.pair(other)?;
        Ok(rows
            .iter()
            .map(|&i| map.as_ref().map_or(i, |m| m[i]))
            .collect())
    };
    let a = aligned(&mean.plan.axes[0])?;
    let b = aligned(&mat.plan.axes[0])?;
    let cols = if cov {
        aligned(&mat.plan.axes[1])?
    } else {
        order(&mat.plan.axes[1])
    };
    let m = cols.len();
    let mut l = Allocation::output(length(&mat.plan.axes)?)?;
    for (i, &p) in b.iter().enumerate() {
        valid(mean.get(a[i]), false)?;
        for (j, &q) in cols.iter().enumerate() {
            l[i * m + j] = valid(mat.get(p * m + q), false)?
        }
    }
    if cov {
        factor(&mut l, axis.len)?
    }
    let normal = Normal(
        Scalar::<Real, T>::zero(),
        StandardDeviation(Scalar::<Real, T>::one()),
    )
    .prepare(ctx.clone())?;
    let mut data = Allocation::output(ctx.n)?;
    let mut z = Allocation::output(m)?;
    for (i, out) in data.chunks_mut(axis.len).enumerate() {
        let mut w = ctx.group(ctx.axes.len() - 1, i)?;
        for x in z.iter_mut() {
            *x = (normal.host)(&mut w)?
        }
        for (j, &p) in rows.iter().enumerate() {
            let mut sum = mean.get(a[j]);
            for k in 0..m {
                sum = sum.binary(Op::Add, l[j * m + k].binary(Op::Multiply, z[k])?)?
            }
            out[p] = valid(sum, false)?;
        }
    }
    Ok(data)
}
macro_rules! vectors {
    ($law:ident,$cov:expr) => {
        impl<T: DType, A: TensorSource<Real, T, 1>, B: TensorSource<Real, T, 2>> Law<Real, T>
            for MultivariateNormal<&Vector<Real, T, A>, $law<&Matrix<Real, T, B>>>
        {
            fn prepare(
                self,
                ctx: Context<'_>,
            ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync>> {
                let data = multivariate(&ctx, self.0.as_tensor(), self.1.0.as_tensor(), $cov)?;
                Ok(cpu(move |w: &mut Words| Ok(data[w.offset])))
            }
        }
    };
}
vectors!(Covariance, true);
vectors!(Factor, false);
/// Select a fully validated distribution from a finite family of laws.
#[derive(Clone, Copy)]
pub struct Mixture<W, L>(pub W, pub L);
impl<D: Domain, T: DType, W: Source, L: Law<D, T> + Clone, const K: usize> Law<D, T>
    for Mixture<W, &[L; K]>
{
    fn prepare(
        self,
        ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        if self.0.axis().len != K {
            return Err(mismatch("mixture support"));
        }
        let draw = self.0.prepare()?;
        let laws = self
            .1
            .iter()
            .cloned()
            .enumerate()
            .map(|(i, x)| x.prepare(ctx.child(1 + i as u64)))
            .collect::<Result<Vec<_>>>()?;
        Ok(cpu(move |w: &mut Words| {
            let i = draw(&mut w.fork(0))?;
            (laws[i].host)(&mut w.fork(1 + i as u64))
        }))
    }
}
