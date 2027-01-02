//! Finite supports. Keep visible order separate from canonical sample order.
use super::{engine::Words, laws::Prepared, *};
use crate::accelerator::Route;
use crate::{
    destination::Slot,
    family::Axes,
    index::mismatch,
    value_math::{component, exact},
    *,
};
use num_bigint::{BigInt, BigUint, Sign};
fn encode(v: &Key, out: &mut Vec<u8>) {
    match v {
        Key::Integer(n) => {
            out.push(1);
            out.extend(n.to_le_bytes())
        }
        Key::Label(s) => {
            out.push(2);
            out.extend((s.len() as u64).to_le_bytes());
            out.extend(s.as_bytes())
        }
        Key::Tuple(items) => {
            out.push(3);
            out.extend((items.len() as u64).to_le_bytes());
            for x in items {
                encode(x, out)
            }
        }
    }
}
pub(super) fn order(axis: &Axis) -> Vec<usize> {
    let mut positions: Vec<_> = (0..axis.len).collect();
    if let Some(ids) = axis.describe().indices {
        positions.sort_by_cached_key(|&p| {
            let mut bytes = Vec::new();
            encode(ids[p].describe().key, &mut bytes);
            bytes
        });
    }
    positions
}
pub(super) fn integer<T: DType>(v: Scalar<Real, T>) -> Result<u128> {
    match T::FORMAT {
        Format::Unsigned(_) => Ok(T::bits(v.parts[0])),
        Format::Signed(_) if v.parts[0] >= T::Word::default() => Ok(T::bits(v.parts[0])),
        _ => Err(invalid("expected nonnegative integer")),
    }
}
pub(super) fn count<T: DType>(n: u128) -> Result<Scalar<Real, T>> {
    let bits = match T::FORMAT {
        Format::Unsigned(k) => k,
        Format::Signed(k) => k - 1,
        _ => return Err(invalid("integer output required")),
    };
    if n.checked_shr(bits).unwrap_or_default() != 0 {
        return Err(Error::new(
            "sample",
            Category::Arithmetic,
            Reason::Overflow,
            "sample count exceeds output dtype",
        ));
    }
    Ok(Scalar {
        parts: [T::decode(n)],
    })
}
#[derive(Debug)]
struct Fenwick(Allocation<u128>);
impl Fenwick {
    fn new(values: impl Iterator<Item = u128>) -> Result<Self> {
        let mut tree: Vec<_> = std::iter::once(0).chain(values).collect();
        for i in 1..tree.len() {
            let j = i + i.isolate_lowest_one();
            if j < tree.len() {
                tree[j] += tree[i]
            }
        }
        Ok(Self(Allocation::from_vec(tree)?))
    }
    fn change(&mut self, p: usize, old: u128, new: u128) {
        let mut i = p + 1;
        while i < self.0.len() {
            self.0[i] = self.0[i] - old + new;
            i += i.isolate_lowest_one()
        }
    }
    fn prefix(&self, mut i: usize) -> u128 {
        let mut s = 0;
        while i > 0 {
            s += self.0[i];
            i &= i - 1
        }
        s
    }
    fn locate(&self, mut r: u128) -> usize {
        let mut index = 0;
        let mut bit = 1 << self.0.len().ilog2();
        while bit > 0 {
            let x = index + bit;
            if x < self.0.len() && self.0[x] < r {
                index = x;
                r -= self.0[x]
            }
            bit >>= 1
        }
        index
    }
}
/// Checked total and maximum of a finite mass measure.
pub struct MassInfo {
    /// Number of items, including zero mass.
    pub items: usize,
    /// Current total weight.
    pub total: Scalar<Real, U128>,
    /// Maximum total supported by this object.
    pub capacity: Scalar<Real, U128>,
    /// Whether canonical sampling order differs from visible order.
    pub reordered: bool,
}
/// An independent integer measure with logarithmic updates and order statistics.
#[derive(Debug)]
pub struct IntegerWeights<T: DType> {
    pub(crate) axis: Axis,
    pub(crate) weights: Allocation<Scalar<Real, T>>,
    order: Allocation<usize>,
    inverse: Allocation<usize>,
    visible: Fenwick,
    canonical: Fenwick,
    total: u128,
    pub(crate) capacity: u128,
}
impl<T: DType> IntegerWeights<T> {
    /// Snapshot a vector without converting weights to floating point.
    pub fn new<B: TensorSource<Real, T, 1>>(counts: &Vector<Real, T, B>) -> Result<Self> {
        let v = counts.as_tensor();
        Self::build(
            v.plan.axes[0].clone(),
            (0..v.plan.axes[0].len).map(|p| v.get(p)).collect(),
            u128::MAX,
        )
    }
    pub(crate) fn build(axis: Axis, values: Vec<Scalar<Real, T>>, capacity: u128) -> Result<Self> {
        count::<T>(0)?;
        let mut total = 0u128;
        for &v in &values {
            total = total
                .checked_add(integer(v)?)
                .filter(|&n| n <= capacity)
                .ok_or_else(|| Error::capacity("integer weights"))?
        }
        if values.len() != axis.len {
            return Err(mismatch("weights"));
        }
        let order = order(&axis);
        let mut inverse = vec![0; axis.len];
        for (i, &p) in order.iter().enumerate() {
            inverse[p] = i
        }
        let visible = Fenwick::new(values.iter().map(|x| T::bits(x.parts[0])))?;
        let canonical = Fenwick::new(order.iter().map(|&p| T::bits(values[p].parts[0])))?;
        Ok(Self {
            axis,
            visible,
            canonical,
            order: Allocation::from_vec(order)?,
            inverse: Allocation::from_vec(inverse)?,
            weights: Allocation::from_vec(values)?,
            total,
            capacity,
        })
    }
    /// Set the total bound during construction.
    pub fn bounded(mut self, maximum: Scalar<Real, U128>) -> Result<Self> {
        if maximum.parts[0] < self.total {
            return Err(Error::capacity("integer weights"));
        }
        self.capacity = maximum.parts[0];
        Ok(self)
    }
    /// Current mass and capacity.
    pub fn describe(&self) -> MassInfo {
        MassInfo {
            items: self.axis.len,
            total: Scalar {
                parts: [self.total],
            },
            capacity: Scalar {
                parts: [self.capacity],
            },
            reordered: self.order.iter().enumerate().any(|(i, &j)| i != j),
        }
    }
    /// Locate a one-based order in the original declared sequence.
    pub fn item_at_mass_order(&self, rank: Scalar<Real, U128>) -> Result<Member> {
        let r = rank.parts[0];
        if r == 0 || r > self.total {
            return Err(invalid("mass order outside support"));
        }
        let p = self.visible.locate(r);
        Ok(self
            .axis
            .describe()
            .indices
            .map_or(Member::Position(p + 1), |v| Member::Identity(v[p].clone())))
    }
    /// Remove one item's entire mass from just this sampling request.
    pub fn excluding(&self, at: impl Into<Member>) -> Result<Except<'_, T>> {
        Ok(Except(self, self.position(at.into())?))
    }
    fn position(&self, at: Member) -> Result<usize> {
        match at {
            Member::Identity(i) => self.axis.position(&i),
            Member::Position(i) => index::position(i, self.axis.len),
        }
    }
    fn apply(&mut self, p: usize, v: Scalar<Real, T>) {
        let old = T::bits(self.weights[p].parts[0]);
        let new = T::bits(v.parts[0]);
        self.visible.change(p, old, new);
        self.canonical.change(self.inverse[p], old, new);
        self.weights[p] = v;
        self.total = self.total - old + new;
    }
    fn change(&mut self, (from, to, v): (Member, Option<Member>, Scalar<Real, T>)) -> Result<()> {
        let p = self.position(from)?;
        let a = integer(self.weights[p])?;
        let n = integer(v)?;
        if let Some(other) = to {
            let q = self.position(other)?;
            let remainder = count::<T>(
                a.checked_sub(n)
                    .ok_or_else(|| invalid("insufficient mass"))?,
            )?;
            if p == q {
                return Ok(());
            }
            let sum = count::<T>(
                integer(self.weights[q])?
                    .checked_add(n)
                    .ok_or_else(|| Error::capacity("transfer"))?,
            )?;
            self.apply(p, remainder);
            self.apply(q, sum);
        } else {
            if n > self.capacity - (self.total - a) {
                return Err(Error::capacity("replacement"));
            }
            self.apply(p, v);
        }
        Ok(())
    }
}
type NextWeights<T, S> = Calculation<IntegerWeights<T>, <S as Slot<IntegerWeights<T>>>::Next>;
impl<T: DType, S: Slot<IntegerWeights<T>>> Calculation<IntegerWeights<T>, S> {
    fn update(
        self,
        op: &'static str,
        args: (Member, Option<Member>, Scalar<Real, T>),
    ) -> Result<NextWeights<T, S>> {
        self.dispatch(
            Route::Host(op),
            args,
            |src, args| {
                let mut copy =
                    IntegerWeights::build(src.axis.clone(), src.weights.to_vec(), src.capacity)?;
                copy.change(args)?;
                Ok(copy)
            },
            IntegerWeights::change,
        )
    }
    /// Set one mass after checking capacity.
    pub fn weight_replacement(
        self,
        item: impl Into<Member>,
        mass: Scalar<Real, T>,
    ) -> Result<NextWeights<T, S>> {
        self.update("weight_replacement", (item.into(), None, mass))
    }
    /// Transfer an exact quantity between two items.
    pub fn weight_transfer(
        self,
        from: impl Into<Member>,
        to: impl Into<Member>,
        amount: Scalar<Real, T>,
    ) -> Result<NextWeights<T, S>> {
        self.update("weight_transfer", (from.into(), Some(to.into()), amount))
    }
}
/// A temporary single-exclusion sampling law.
pub struct Except<'a, T: DType>(&'a IntegerWeights<T>, usize);
/// Unnormalized real weights.
pub struct RelativeWeights<V>(pub V);
/// Uniform weighting of entries, retaining repeated values.
pub struct Weighting;
impl Weighting {
    /// All entries receive the same mass.
    pub const EQUAL: Equal = Equal;
}
/// Equal masses.
pub struct Equal;
/// Select one item with a specified interpretation.
pub struct Categorical<W, O>(pub W, pub O);
/// Category outcome modes.
pub struct Outcome;
/// An existing identity.
pub struct Label;
/// One-based component position.
pub struct Ordinal;
impl Outcome {
    /// Return a category from a labelled support.
    pub const IDENTITY: Label = Label;
    /// Return a one-based integer scalar.
    pub const POSITION: Ordinal = Ordinal;
}
/// Draw actual values instead of identities or positions.
pub struct Choice<V, W>(pub V, pub W);
/// Allocate a specified integer total by descending fractional remainder.
pub struct LargestRemainder<V, T>(pub V, pub T);

pub(super) fn masses<T: DType>(v: View<'_, Real, T, 1>, normalized: bool) -> Result<Vec<BigUint>> {
    if !matches!(T::FORMAT, Format::Binary { .. }) {
        return Err(invalid("floating probabilities required"));
    }
    let mut scaled = Vec::new();
    let mut exp = 0;
    for i in 0..v.plan.axes[0].len {
        let (n, p) = exact::<T>(v.get(i).parts[0])?;
        if n.sign() == Sign::Minus {
            return Err(invalid("negative probability"));
        }
        exp = exp.min(p);
        scaled.push((n.into_parts().1, p));
    }
    let result: Vec<_> = scaled
        .into_iter()
        .map(|(n, p)| n << ((p - exp) as usize))
        .collect();
    let total: BigUint = result.iter().sum();
    if total == BigUint::ZERO || normalized && component::<T>(&BigInt::from(total), exp)? != T::ONE
    {
        return Err(invalid("invalid mass total"));
    }
    Ok(result)
}
pub(super) fn below(words: &mut Words, total: &BigUint) -> Result<BigUint> {
    if let Ok(n) = u128::try_from(total) {
        return Ok(BigUint::from(words.bounded(n - 1)?));
    }
    let width = (total - 1u8).bits() as u32;
    loop {
        let mut x = BigUint::ZERO;
        for shift in (0..width).step_by(32) {
            x += BigUint::from(words.bits((width - shift).min(32))?) << shift
        }
        if &x < total {
            return Ok(x);
        }
    }
}
pub(super) trait Source: Sync + Sized {
    fn axis(&self) -> Axis;
    fn table(&self) -> Result<Vec<BigUint>>;
    fn prepare(self) -> Result<impl Fn(&mut Words) -> Result<usize> + Sync> {
        let weights = self.table()?;
        let order = order(&self.axis());
        let mut total = BigUint::ZERO;
        let cumulative: Vec<_> = order
            .iter()
            .map(|&p| {
                total += &weights[p];
                total.clone()
            })
            .collect();
        if total == BigUint::ZERO {
            return Err(invalid("empty measure"));
        }
        Ok(move |words: &mut Words| {
            let r = below(words, &total)?;
            Ok(order[cumulative.partition_point(|v| v <= &r)])
        })
    }
    fn last(&self) -> Result<usize> {
        self.table()?
            .iter()
            .rposition(|x| x != &BigUint::ZERO)
            .ok_or_else(|| invalid("empty measure"))
    }
}
impl<T: DType, B: TensorSource<Real, T, 1> + Sync> Source for &Vector<Real, T, B> {
    fn axis(&self) -> Axis {
        self.as_tensor().plan.axes[0].clone()
    }
    fn table(&self) -> Result<Vec<BigUint>> {
        masses(self.as_tensor(), true)
    }
}
impl<T: DType, B: TensorSource<Real, T, 1> + Sync> Source for RelativeWeights<&Vector<Real, T, B>> {
    fn axis(&self) -> Axis {
        self.0.as_tensor().plan.axes[0].clone()
    }
    fn table(&self) -> Result<Vec<BigUint>> {
        masses(self.0.as_tensor(), false)
    }
}

fn draw_integer<T: DType>(
    w: &IntegerWeights<T>,
    excluded: Option<usize>,
) -> Result<impl Fn(&mut Words) -> Result<usize> + Sync> {
    let skip = excluded.map_or(0, |p| T::bits(w.weights[p].parts[0]));
    let start = excluded.map_or(0, |p| w.canonical.prefix(w.inverse[p]));
    let total = w.total - skip;
    if total == 0 {
        return Err(invalid("empty integer measure"));
    }
    Ok(move |words: &mut Words| {
        let mut r = words.bounded(total - 1)? + 1;
        if r > start {
            r += skip
        }
        Ok(w.order[w.canonical.locate(r)])
    })
}
impl<T: DType> Source for &IntegerWeights<T> {
    fn axis(&self) -> Axis {
        self.axis.clone()
    }
    fn table(&self) -> Result<Vec<BigUint>> {
        Ok(self
            .weights
            .iter()
            .map(|v| BigUint::from(T::bits(v.parts[0])))
            .collect())
    }
    fn prepare(self) -> Result<impl Fn(&mut Words) -> Result<usize> + Sync> {
        draw_integer(self, None)
    }
    fn last(&self) -> Result<usize> {
        if self.total == 0 {
            Err(invalid("empty measure"))
        } else {
            Ok(self.visible.locate(self.total))
        }
    }
}
impl<T: DType> Source for Except<'_, T> {
    fn axis(&self) -> Axis {
        self.0.axis.clone()
    }
    fn table(&self) -> Result<Vec<BigUint>> {
        let mut t = self.0.table()?;
        t[self.1] = BigUint::ZERO;
        Ok(t)
    }
    fn prepare(self) -> Result<impl Fn(&mut Words) -> Result<usize> + Sync> {
        draw_integer(self.0, Some(self.1))
    }
    fn last(&self) -> Result<usize> {
        let end = self.0.last()?;
        if end != self.1 {
            return Ok(end);
        }
        let mass = self.0.visible.prefix(end);
        if mass == 0 {
            return Err(invalid("empty measure"));
        }
        Ok(self.0.visible.locate(mass))
    }
}
impl<T: DType, W: Source> Law<Real, T> for Categorical<W, Ordinal> {
    fn prepare(
        self,
        _ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<Real, T>> + Sync>> {
        count::<T>(self.0.last()? as u128 + 1)?;
        let draw = self.0.prepare()?;
        Ok(Prepared {
            host: move |words: &mut Words| count(draw(words)? as u128 + 1),
            #[cfg(feature = "cuda")]
            device: None,
        })
    }
}
impl<S, B, W: Source, const N: usize> FamilyContents<Index, N>
    for Random<S, B, Categorical<W, Label>>
where
    Random<S, B, Categorical<W, Ordinal>>: Contents<Real, Usize, N>,
{
    fn construct(self, members: Axes, axes: Axes) -> Result<Family<Index, N>> {
        let support = self.2.0.axis();
        let axes = crate::statistics::membership(members, axes, &support)?;
        let n = index::length(&axes)?;
        Random(self.0, self.1, Categorical(self.2.0, Outcome::POSITION)).initialize(
            &axes,
            n,
            |data: Storage<Real, Usize>| {
                Family::identities(
                    axes.clone(),
                    support,
                    data.iter().map(|v| v.parts[0] - 1).collect(),
                )
            },
        )
    }
}
impl Index {
    /// Draw one identity from a labelled finite measure.
    #[allow(private_bounds)]
    pub fn new<S, B, W>(source: Random<S, B, Categorical<W, Label>>) -> Result<Self>
    where
        W: Source,
        Random<S, B, Categorical<W, Ordinal>>: Contents<Real, Usize, 0>,
    {
        let axis = source.2.0.axis();
        let labels = axis
            .describe()
            .indices
            .ok_or_else(|| invalid("missing category labels"))?;
        Random(
            source.0,
            source.1,
            Categorical(source.2.0, Outcome::POSITION),
        )
        .initialize(&[], 1, |data: Storage<Real, Usize>| {
            Ok(labels[data.get(0).parts[0] - 1].clone())
        })
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1> + Sync, W: Source> Law<D, T>
    for Choice<&Vector<D, T, B>, W>
{
    fn prepare(
        self,
        _ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        let view = self.0.as_tensor();
        let map = self.1.axis().pair(&view.plan.axes[0])?;
        let draw = self.1.prepare()?;
        Ok(Prepared {
            host: move |words: &mut Words| {
                let p = draw(words)?;
                Ok(view.get(map.as_ref().map_or(p, |v| v[p])))
            },
            #[cfg(feature = "cuda")]
            device: None,
        })
    }
}
impl<D: Domain, T: DType, B: TensorSource<D, T, 1> + Sync> Law<D, T>
    for Choice<&Vector<D, T, B>, Equal>
{
    fn prepare(
        self,
        _ctx: Context<'_>,
    ) -> Result<Prepared<impl Fn(&mut Words) -> Result<Scalar<D, T>> + Sync>> {
        let view = self.0.as_tensor();
        let positions = order(&view.plan.axes[0]);
        if positions.is_empty() {
            return Err(invalid("empty choices"));
        }
        Ok(Prepared {
            host: move |words: &mut Words| {
                Ok(view.get(positions[words.bounded((positions.len() - 1) as u128)? as usize]))
            },
            #[cfg(feature = "cuda")]
            device: None,
        })
    }
}
impl<T: DType, F: DType, B: TensorSource<Real, F, 1>> Contents<Real, T, 1>
    for LargestRemainder<&Vector<Real, F, B>, Scalar<Real, T>>
{
    fn initialize<R>(
        self,
        axes: &[Axis; 1],
        _: usize,
        finish: impl FnOnce(Storage<Real, T>) -> Result<R>,
    ) -> Result<R> {
        let n = integer(self.1)?;
        let v = self.0.as_tensor();
        let map = axes[0].pair(&v.plan.axes[0])?;
        let weights = masses(v, false)?;
        let total: BigUint = weights.iter().sum();
        let mut remainders = Vec::new();
        let mut counts = Vec::new();
        let mut left = n;
        for (i, w) in weights.into_iter().enumerate() {
            let mass = w * n;
            let q = u128::try_from(&mass / &total).map_err(|_| Error::capacity("quota"))?;
            left -= q;
            counts.push(q);
            remainders.push((mass % &total, i));
        }
        remainders.sort_by(|a, b| b.0.cmp(&a.0));
        for (_, i) in remainders.into_iter().take(left as usize) {
            counts[i] += 1
        }
        let output = (0..counts.len())
            .map(|i| count(counts[map.as_ref().map_or(i, |v| v[i])]))
            .collect::<Result<Vec<_>>>()?;
        finish(Storage::dense(Owner::fresh(), output)?)
    }
}
