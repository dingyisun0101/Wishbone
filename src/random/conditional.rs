//! A joint request consumes one stream step. Both outputs are constructed
//! before publishing either one. Conditional tables are validated in full.
use super::{
    engine::Words,
    finite::{self, Label, Ordinal, Source},
    laws::Prepared,
    *,
};
use crate::{discrete::Boundary, index::length, *};
use num_bigint::BigUint;

/// Initial finite measure and the conditional law of the second outcome.
pub struct Joint<W, K>(pub W, pub K);
/// Conditional distributions in the stated row order, sharing a common codomain.
pub struct ConditionalRows<'a, W>(pub &'a Axis, pub &'a [W]);
/// Integer displacements, their finite distribution and an explicit boundary map.
/// Positions in the source support give the output coordinate system.
/// Use a vector of scalar steps and one boundary on a line. On a product
/// use a family of vectors and one (axis, boundary) per component.
pub struct Increments<V, W, B>(pub V, pub W, pub B);
struct Table {
    positions: Vec<usize>,
    cumulative: Vec<BigUint>,
}
impl Table {
    fn new(axis: &Axis, masses: Vec<BigUint>) -> Result<Self> {
        let positions = finite::order(axis);
        let mut total = BigUint::ZERO;
        let cumulative = positions
            .iter()
            .map(|&p| {
                total += &masses[p];
                total.clone()
            })
            .collect();
        if total == BigUint::ZERO {
            return Err(invalid("empty conditional law"));
        }
        Ok(Self {
            positions,
            cumulative,
        })
    }
    fn draw(&self, w: &mut Words) -> Result<usize> {
        let x = finite::below(w, self.cumulative.last().unwrap())?;
        Ok(self.positions[self.cumulative.partition_point(|end| end <= &x)])
    }
}
pub(super) trait Kernel {
    fn support(&self, start: &Axis) -> Result<Axis>;
    fn bind(self, start: Axis) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync>;
}
impl<T: DType, B: TensorSource<Real, T, 2>> Kernel for &Matrix<Real, T, B> {
    fn support(&self, _: &Axis) -> Result<Axis> {
        Ok(self.as_tensor().plan.axes[1].clone())
    }
    fn bind(self, start: Axis) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync> {
        let v = self.as_tensor();
        let [source, target] = &v.plan.axes;
        let rows = start.pair(source)?;
        let mut tables = vec![];
        for i in 0..source.len {
            let row = rows.as_ref().map_or(i, |m| m[i]);
            let plan = v.plan.select::<1>(
                Selection([AxisSelection::fix(row + 1), AxisSelection::ALL]),
                false,
            )?;
            let masses = finite::masses(View::from_parts(v.storage, plan), true)
                .map_err(|e| e.at(vec![row + 1]))?;
            tables.push(Table::new(target, masses)?);
        }
        Ok(move |i: usize, w: &mut Words| tables[i].draw(w))
    }
}
impl<W: Source> Kernel for W {
    fn support(&self, _: &Axis) -> Result<Axis> {
        Ok(self.axis())
    }
    fn bind(self, _: Axis) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync> {
        let draw = self.prepare()?;
        Ok(move |_, w: &mut Words| draw(w))
    }
}
impl<W: Source> Kernel for ConditionalRows<'_, W> {
    fn support(&self, _: &Axis) -> Result<Axis> {
        self.1
            .first()
            .map(Source::axis)
            .ok_or_else(|| invalid("empty conditional rows"))
    }
    fn bind(self, start: Axis) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync> {
        let target = self.support(&start)?;
        let rows = start.pair(self.0)?;
        if self.1.len() != start.len {
            return Err(invalid("one conditional law per row"));
        }
        let mut tables = vec![];
        for i in 0..start.len {
            let w = &self.1[rows.as_ref().map_or(i, |r| r[i])];
            let cols = target.pair(&w.axis())?;
            let mut masses = w.table()?;
            if let Some(map) = cols {
                masses = map.into_iter().map(|i| masses[i].clone()).collect()
            }
            tables.push(Table::new(&target, masses)?)
        }
        Ok(move |i: usize, w: &mut Words| tables[i].draw(w))
    }
}
fn increments<T: DType, W: Source, const N: usize>(
    start: Axis,
    steps: Axis,
    weights: W,
    axes: [(usize, Boundary); N],
    value: impl Fn(usize, usize) -> Scalar<Real, T>,
) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync> {
    if N == 0 || !matches!(T::FORMAT, Format::Signed(_) | Format::Unsigned(_)) {
        return Err(invalid("nonempty integer displacements required"));
    }
    let mut stride = 1usize;
    for (n, boundary) in axes {
        if n == 0 || boundary.position(-1, n).is_none() {
            return Err(invalid("each displacement requires a total boundary map"));
        }
        stride = stride
            .checked_mul(n)
            .ok_or_else(|| invalid("product extent overflow"))?;
    }
    if start.len != stride {
        return Err(invalid("source support must span the product domain"));
    }
    let rows = weights.axis();
    let map = rows.pair(&steps)?;
    let mut offsets = crate::storage::buffer(rows.len)?;
    for i in 0..rows.len {
        let row = map.as_ref().map_or(i, |m| m[i]);
        let mut offset = [0_i128; N];
        for (j, &(n, _)) in axes.iter().enumerate() {
            let x = value(row, j);
            let (integer, p) = crate::value_math::exact::<T>(x.parts[0])?;
            debug_assert_eq!(p, 0);
            let d = i128::try_from(integer).map_err(|_| invalid("displacement overflow"))?;
            d.checked_add(n as i128)
                .ok_or_else(|| invalid("coordinate overflow"))?;
            offset[j] = d;
        }
        offsets.push(offset);
    }
    let offsets = crate::memory::Allocation::from_vec(offsets)?;
    let draw = weights.prepare()?;
    // All mixed-radix places fit because the full product was checked.
    Ok(move |mut i: usize, w: &mut Words| {
        let d = &offsets[draw(w)?];
        let mut j = 0;
        let mut stride = 1;
        for k in (0..N).rev() {
            let (n, b) = axes[k];
            let p = b
                .position((i % n) as i128 + d[k], n)
                .ok_or_else(|| invalid("unmapped outcome"))?;
            j += stride * p;
            i /= n;
            stride *= n;
        }
        Ok(j)
    })
}
impl<T: DType, W: Source> Kernel for Increments<&Vector<Real, T>, W, Boundary> {
    fn support(&self, start: &Axis) -> Result<Axis> {
        Ok(start.clone())
    }
    fn bind(self, start: Axis) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync> {
        let v = self.0.as_tensor();
        let n = start.len;
        increments(
            start,
            v.plan.axes[0].clone(),
            self.1,
            [(n, self.2)],
            move |row, _| v.get(row),
        )
    }
}
impl<T: DType, W: Source, const N: usize> Kernel
    for Increments<&Family<Vector<Real, T>>, W, [(&Axis, Boundary); N]>
{
    fn support(&self, start: &Axis) -> Result<Axis> {
        Ok(start.clone())
    }
    fn bind(self, start: Axis) -> Result<impl Fn(usize, &mut Words) -> Result<usize> + Sync> {
        let v = self.0.as_tensor();
        if v.plan.axes[1].len != N {
            return Err(invalid("one displacement component per axis"));
        }
        let axes = self.2.map(|(a, b)| (a.len, b));
        increments(
            start,
            v.plan.axes[0].clone(),
            self.1,
            axes,
            move |row, k| v.get(row * N + k),
        )
    }
}
// This private intermediate allows the regular checked parallel execution
// and cursor transaction to be shared with every other distribution.
struct Pair<W, K>(Joint<W, K>);
impl<W: Source, K: Kernel> Law<Real, U128> for Pair<W, K> {
    fn prepare(
        self,
        _: &Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, U128>> + Sync>> {
        let Joint(source, kernel) = self.0;
        let a = source.axis();
        let first = source.prepare()?;
        let second = kernel.bind(a)?;
        Ok(Prepared {
            #[cfg(feature = "cuda")]
            device: None,
            host: move |w: &mut Words| {
                let i = first(&mut w.fork(1))?;
                let j = second(i, &mut w.fork(2))?;
                Ok(Scalar {
                    parts: [((i as u128) << 64) | (j as u128)],
                })
            },
        })
    }
}
#[doc(hidden)]
pub trait PairOutput<const N: usize> {
    type Item;
    fn output(axes: [Axis; N], support: Axis, positions: Vec<usize>) -> Result<Self::Item>;
}
impl<const N: usize> PairOutput<N> for Label {
    type Item = Family<Index, N>;
    fn output(axes: [Axis; N], support: Axis, positions: Vec<usize>) -> Result<Self::Item> {
        Family::identities(axes, support, positions)
    }
}
impl<const N: usize> PairOutput<N> for Ordinal {
    type Item = Family<Scalar<Real, Usize>, N>;
    fn output(axes: [Axis; N], _: Axis, positions: Vec<usize>) -> Result<Self::Item> {
        Family::new(
            axes,
            [],
            Values(
                positions
                    .into_iter()
                    .map(|i| Scalar::<Real, Usize> { parts: [i + 1] })
                    .collect::<Vec<_>>(),
            ),
        )
    }
}
#[allow(private_bounds)]
impl<S, B, W: Source, K: Kernel> Random<S, B, Joint<W, K>> {
    /// Draw the two families in a single transaction. Use a singleton axis
    /// and Draw::origin to evaluate one address of a larger batch.
    pub fn sample_pair<const N: usize, O: PairOutput<N>>(
        self,
        axes: [Axis; N],
        _: O,
    ) -> Result<(O::Item, O::Item)>
    where
        Random<S, B, Pair<W, K>>: Contents<Real, U128, N>,
    {
        let start = self.2.0.axis();
        let end = self.2.1.support(&start)?;
        let n = length(&axes)?;
        Random(self.0, self.1, Pair(self.2)).initialize(&axes, n, |data: Storage<Real, U128>| {
            let mut x = crate::storage::buffer(n)?;
            let mut y = crate::storage::buffer(n)?;
            for pair in data.iter() {
                x.push((pair.parts[0] >> 64) as usize);
                y.push((pair.parts[0] as u64) as usize);
            }
            Ok((
                O::output(axes.clone(), start, x)?,
                O::output(axes.clone(), end, y)?,
            ))
        })
    }
}
