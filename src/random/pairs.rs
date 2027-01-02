//! Addressed pair laws. An item is a pure function of its address.
//! A fresh child address for every radial attempt keeps retries local.
use super::{conditional::Kernel, engine::Words, finite::Source, *};
use crate::accelerator::Route;
use crate::{F64, I128, U64, discrete::Boundary};
type Distance = Scalar<Real, F64>;
type Integer = Scalar<Real, I128>;

/// Quantize each signed Cartesian displacement after sampling the radius.
#[derive(Clone, Copy, Debug)]
pub enum Quantization {
    /// Round toward zero.
    Truncate,
    /// Round ties away from zero.
    Nearest,
}
/// Whether to condition the *raw* displacement on being nonzero.
#[derive(Clone, Copy, Debug)]
pub enum Origin {
    /// Include zero offsets.
    Include,
    /// Redraw the radius and direction together until the offset is nonzero.
    Exclude,
}
/// A lattice displacement law. Radius is measured in sites, independently of physical spacing.
pub enum StepLaw<const N: usize> {
    /// A fixed integer displacement.
    Fixed([Integer; N]),
    /// Isotropic direction and a uniform radius on `[lower, upper]`, allowing a point mass.
    UniformRadius(Distance, Distance, Quantization, Origin),
    /// Isotropic direction and density proportional to r^(-1-a) on a positive interval.
    PowerRadius(Distance, Distance, Distance, Quantization, Origin),
    /// Choose among validated laws by exact integer weight. The branch is held during rejection.
    Mixture(Vec<(Scalar<Real, U64>, Self)>),
}
/// Raw one-based source, signed offset, unbounded one-based target and mapped target.
#[derive(Debug, Clone, Copy)]
pub struct LatticePair<const N: usize> {
    /// Source site.
    pub source: Canonical<N>,
    /// Signed increment before mapping.
    pub displacement: [Integer; N],
    /// Source plus increment, including positions outside the domain.
    pub raw: [Integer; N],
    /// Site after applying every declared boundary.
    pub target: Canonical<N>,
}
/// Prepared indexed distribution. All access methods share one address mapping.
pub struct PairSequence<F, T> {
    sample: F,
    marker: std::marker::PhantomData<fn() -> T>,
}
impl<F: Fn(usize) -> Result<T> + Sync, T: Send> PairSequence<F, T> {
    /// One sample at a one-based global position.
    pub fn pair_at(&self, position: usize) -> Result<T> {
        crate::runtime::run("pair_at", None, "index", 1, || {
            let _placement = crate::accelerator::enter(None, Route::Host("pair_at"))?;
            if position == 0 {
                return Err(invalid("positions start at one"));
            }
            (self.sample)(position)
        })
    }
    fn batch(&self, first: usize, len: usize) -> Result<Vec<T>> {
        crate::runtime::run("sample_pairs", None, "index", len, || {
            let _placement = crate::accelerator::enter(None, Route::Host("sample_pairs"))?;
            if first == 0 || first.checked_add(len.saturating_sub(1)).is_none() {
                return Err(invalid("pair range"));
            }
            let mut staged = crate::storage::buffer(len)?;
            staged.resize_with(len, || None);
            crate::cpu::blocks(&mut staged, 1024, 32, |start, slice| {
                for (i, entry) in slice.iter_mut().enumerate() {
                    *entry = Some(
                        (self.sample)(first + start + i)
                            .map_err(|e| e.at(vec![first + start + i]))?,
                    );
                }
                Ok(())
            })?;
            Ok(staged.into_iter().map(Option::unwrap).collect())
        })
    }
    /// Replace a caller's batch after every address succeeds.
    pub fn fill_pairs(&self, first: usize, len: usize, out: &mut Vec<T>) -> Result<()> {
        let staging = self.batch(first, len)?;
        out.clear();
        out.extend(staging);
        Ok(())
    }
    /// Ordered iteration over parallel batches. At most 16,384 items are prepared at once.
    pub fn pairs(&self, first: usize, len: usize) -> Result<impl Iterator<Item = Result<T>> + '_> {
        if first == 0 || first.checked_add(len.saturating_sub(1)).is_none() {
            return Err(invalid("pair range"));
        }
        let mut left = len;
        let mut block = Vec::new().into_iter();
        Ok(std::iter::from_fn(move || {
            if let Some(v) = block.next() {
                return Some(Ok(v));
            }
            if left == 0 {
                return None;
            }
            let n = left.min(16384);
            let next = self.batch(first + (len - left), n);
            left -= n;
            match next {
                Ok(items) => {
                    block = items.into_iter();
                    block.next().map(Ok)
                }
                Err(e) => {
                    left = 0;
                    Some(Err(e))
                }
            }
        }))
    }
}
fn sequence<T: Send, F: Fn(&mut Words) -> Result<T> + Sync>(
    stream: &RandomStream,
    draw: Draw,
    sample: F,
) -> Result<PairSequence<impl Fn(usize) -> Result<T> + Sync + use<T, F>, T>> {
    if draw.origin.is_some() || draw.explicit.is_some() {
        return Err(invalid("use an explicit global pair position"));
    }
    let axis = [Axis::new(1, None)];
    let bound = stream.axes()?;
    if !bound.is_empty()
        && (bound.len() != 1 || bound[0].set_id().is_some() || bound[0].describe().role.is_some())
    {
        return Err(invalid("pair positions require one unlabeled axis"));
    }
    let prefix = Prefix::new(stream.info.seed, &stream.info.path, draw.index, 1);
    let seed =
        (stream.info.generator == generator::Generator::SplitMix64).then_some(stream.info.seed);
    Ok(PairSequence {
        sample: move |p| {
            let mut w = prefix.words(prefix.counter(&axis, [p], &[1]));
            if let Some(seed) = seed {
                let a = prefix.address(&axis, &[p], &[1]);
                let read = |i: usize| u64::from_le_bytes(a[i..i + 8].try_into().unwrap());
                w.split(seed, draw.index, read(0), Component(read(8), read(16), 0));
            }
            w.offset = p - 1;
            sample(&mut w)
        },
        marker: std::marker::PhantomData,
    })
}
type Positions = (usize, usize);
#[allow(private_bounds)]
impl<W: Source, K: Kernel> Random<&RandomStream, Draw, Joint<W, K>> {
    /// Bind a finite joint law to a one-dimensional stream of one-based support positions.
    pub fn indexed_pairs(
        self,
    ) -> Result<PairSequence<impl Fn(usize) -> Result<Positions> + Sync + use<W, K>, Positions>>
    {
        let Joint(source, kernel) = self.2;
        let axis = source.axis();
        kernel.support(&axis)?;
        let first = source.prepare()?;
        let second = kernel.bind(axis)?;
        sequence(self.0, self.1, move |w| {
            let i = first(&mut w.fork(1))?;
            Ok((i + 1, second(i, &mut w.fork(2))? + 1))
        })
    }
}
#[allow(private_bounds)]
impl<W: Source, const N: usize> Random<&RandomStream, Draw, Joint<W, StepLaw<N>>> {
    /// Prepare displacement samples on a row-major product of positional axes.
    pub fn lattice_pairs(
        self,
        axes: [(&Axis, Boundary); N],
    ) -> Result<
        PairSequence<impl Fn(usize) -> Result<LatticePair<N>> + Sync + use<W, N>, LatticePair<N>>,
    > {
        let Joint(source, law) = self.2;
        let n = axes.iter().try_fold(1usize, |n, (a, b)| {
            if a.len == 0 || a.set_id().is_some() || b.position(-1, a.len).is_none() {
                return Err(invalid(
                    "expected a nonempty positional axis and a total boundary map",
                ));
            }
            n.checked_mul(a.len)
                .ok_or_else(|| invalid("product overflow"))
        })?;
        if N == 0 || source.axis().len != n || source.axis().set_id().is_some() {
            return Err(invalid("source must span the positional product"));
        }
        let dims = axes.map(|(a, b)| (a.len, b));
        let first = source.prepare()?;
        law.validate(0)?;
        sequence(self.0, self.1, move |w| {
            let mut p = first(&mut w.fork(1))?;
            let step = law.draw(&mut w.fork(2))?;
            let mut start = [0; N];
            let mut raw = [Scalar::zero(); N];
            let mut end = [0; N];
            for k in (0..N).rev() {
                let (len, b) = dims[k];
                start[k] = p % len + 1;
                p /= len;
                let x = (start[k] as i128)
                    .checked_add(step[k])
                    .ok_or_else(|| invalid("raw position overflow"))?;
                raw[k] = Scalar { parts: [x] };
                end[k] = b
                    .position(x - 1, len)
                    .ok_or_else(|| invalid("missing image"))?
                    + 1;
            }
            Ok(LatticePair {
                source: Canonical(start),
                displacement: step.map(|x| Scalar { parts: [x] }),
                raw,
                target: Canonical(end),
            })
        })
    }
}
impl<const N: usize> StepLaw<N> {
    fn validate(&self, depth: u32) -> Result<()> {
        match self {
            Self::Fixed(_) => Ok(()),
            Self::Mixture(parts) => {
                if depth >= 32 || !parts.iter().any(|x| x.0.parts[0] > 0) {
                    return Err(invalid("empty or deeply nested mixture"));
                }
                for (_, law) in parts {
                    law.validate(depth + 1)?
                }
                Ok(())
            }
            Self::UniformRadius(a, b, q, z) | Self::PowerRadius(a, b, _, q, z) => {
                let (a, b) = (a.parts[0], b.parts[0]);
                if let Self::PowerRadius(_, _, e, _, _) = self
                    && (a <= 0.0 || !e.parts[0].is_finite() || e.parts[0] < 0.0)
                {
                    return Err(invalid("invalid radius exponent or lower bound"));
                }
                let min = match q {
                    Quantization::Truncate => 1.,
                    Quantization::Nearest => 0.5,
                };
                if !a.is_finite()
                    || a < 0.
                    || !b.is_finite()
                    || b < a
                    || b >= 2_f64.powi(127)
                    || (matches!(z, Origin::Exclude) && (b < min || b == min && (a < b || N > 1)))
                {
                    return Err(invalid("invalid radius interval or empty conditional law"));
                }
                Ok(())
            }
        }
    }
    fn draw(&self, w: &mut Words) -> Result<[i128; N]> {
        fn open(w: &mut Words) -> Result<f64> {
            Ok((w.bits(52)? as f64 + 0.5) / 4503599627370496.)
        }
        match self {
            Self::Fixed(a) => Ok(a.map(|d| d.parts[0])),
            Self::Mixture(parts) => {
                let total: u128 = parts.iter().map(|x| u128::from(x.0.parts[0])).sum();
                let mut i = w.bounded(total - 1)?;
                for (mass, law) in parts {
                    let n = u128::from(mass.parts[0]);
                    if i < n {
                        return law.draw(w);
                    }
                    i -= n;
                }
                Err(invalid("invalid mixture"))
            }
            Self::UniformRadius(a, b, q, z) | Self::PowerRadius(a, b, _, q, z) => {
                let (a, b) = (a.parts[0], b.parts[0]);
                for _ in 0..65536 {
                    let u = open(w)?;
                    let r = match self {
                        Self::PowerRadius(_, _, e, _, _) => {
                            let k = e.parts[0];
                            let d = b.ln() - a.ln();
                            (a.ln()
                                + if k == 0. {
                                    d * u
                                } else {
                                    -((-k * d).exp_m1() * u).ln_1p() / k
                                })
                            .exp()
                            .clamp(a, b)
                        }
                        _ => a + (b - a) * u,
                    };
                    let mut x = [0.; N];
                    if N == 1 {
                        x[0] = if w.bits(1)? == 1 { 1. } else { -1. }
                    } else {
                        let mut norm = 0.0_f64;
                        for v in &mut x {
                            *v = (-2. * open(w)?.ln()).sqrt()
                                * (std::f64::consts::TAU * open(w)?).cos();
                            norm = norm.hypot(*v);
                        }
                        if norm == 0. {
                            continue;
                        }
                        x.iter_mut().for_each(|v| *v /= norm)
                    }
                    let d = x.map(|v| match q {
                        Quantization::Nearest => (r * v).round() as i128,
                        Quantization::Truncate => (r * v).trunc() as i128,
                    });
                    if matches!(z, Origin::Include) || d.iter().any(|&v| v != 0) {
                        return Ok(d);
                    }
                }
                Err(invalid(
                    "nonzero radius sampling exhausted the attempt limit",
                ))
            }
        }
    }
}
