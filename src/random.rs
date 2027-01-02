//! Reproducible indexed sampling on mathematical axes. Preparations and
//! commits are separate so an invalid destination cannot consume a draw.
use crate::accelerator::Route;
mod conditional;
mod pairs;
pub use pairs::{LatticePair, Origin, PairSequence, Quantization, StepLaw};
mod distributions;
pub use conditional::{ConditionalRows, Increments, Joint};
mod engine;
mod experiment;
pub use experiment::{Experiment, Replicate};
mod finite;
mod joint;
mod laws;
use joint::Context;
pub use joint::*;
mod native;
use crate::memory::{Claim, PlanSlot};
use crate::{
    Axis, Canonical, Category, DType, Domain, Error, Real, Reason, Result, Runtime, Scalar,
    Storage, index::coords, initialization::Contents, memory::Allocation, runtime::Owner,
};
pub use distributions::*;
use engine::Prefix;
pub use finite::{
    Categorical, Choice, IntegerWeights, LargestRemainder, MassInfo, Outcome, RelativeWeights,
    Weighting,
};
use laws::Law;
pub use laws::{
    Bernoulli, Bound,
    Bound::{Excluded, Included},
    Normal, StandardDeviation, Uniform, Variance,
};
pub use native::{NativeInfo, NativeStream};
use std::sync::{Arc, Mutex};

#[derive(Debug)]
struct CounterPlan {
    axes: Vec<Axis>,
    origin: Vec<usize>,
    counters: Vec<[u32; 3]>,
    generation: Arc<()>,
}

fn invalid(detail: &'static str) -> Error {
    Error::new("sample", Category::Constraint, Reason::Mismatch, detail)
}

/// Explicit seed policy.
#[derive(Clone, Copy)]
pub struct Seed(Option<u64>);
impl Seed {
    /// A reproducible seed, including zero.
    pub fn fixed(seed: u64) -> Self {
        Self(Some(seed))
    }
    /// Request fresh system entropy. The resolved seed is retained.
    pub const ENTROPY: Self = Self(None);
}

/// Versioned generator choices.
pub mod generator {
    pub use super::native::Native;
    /// Indexed generator. The versioned mapping also fixes byte order and addressing.
    #[derive(Clone, Copy, Debug, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
    pub enum Generator {
        /// Random123 Philox4x32 with ten rounds.
        Philox4x32_10,
        /// Five-coordinate indexed SplitMix64.
        SplitMix64,
    }
}

impl generator::Generator {
    /// Version one of the five-coordinate profile.
    pub const INDEXED_SPLITMIX64: Self = Self::SplitMix64;
    /// Select a generator and seed together.
    pub fn seeded(self, seed: Seed) -> Seeded {
        Seeded(self, seed)
    }
}
/// Explicit generator with a fixed or entropy-derived seed.
pub struct Seeded(generator::Generator, Seed);
impl From<Seed> for Seeded {
    fn from(seed: Seed) -> Self {
        Self(generator::Generator::Philox4x32_10, seed)
    }
}
/// Replay information independent of worker count and storage.
#[derive(Debug, Clone, PartialEq, Eq, serde::Serialize, serde::Deserialize)]
pub struct StreamInfo {
    /// Resolved seed.
    pub seed: u64,
    /// Ordered purpose strings. A dot does not separate segments.
    pub path: Vec<String>,
    /// Identifier of the next successful nonempty sequential request.
    pub cursor: Option<u64>,
    /// Raw word generator.
    pub generator: generator::Generator,
    /// Coordinate encoding and numerical transform revision.
    pub version: u32,
}

/// An indexed stream with a separate optional sequential cursor.
#[derive(Debug)]
pub struct RandomStream {
    info: StreamInfo,
    bindings: Mutex<Vec<Axis>>,
    counters: Mutex<Arc<PlanSlot<CounterPlan>>>,
}
const INDEXED_MAPPING_VERSION: u32 = 2;

impl RandomStream {
    /// Begin a stream without issuing a draw.
    pub fn new(seed: impl Into<Seeded>) -> Result<Self> {
        let Seeded(generator, seed) = seed.into();
        Runtime::active()?;
        let seed = match seed.0 {
            Some(seed) => seed,
            None => {
                let mut bytes = [0; 8];
                getrandom::fill(&mut bytes).map_err(|e| {
                    Error::new("seed", Category::Resources, Reason::Missing, e.to_string())
                })?;
                u64::from_le_bytes(bytes)
            }
        };
        Self::restore(
            StreamInfo {
                seed,
                path: vec![],
                cursor: Some(0),
                version: INDEXED_MAPPING_VERSION,
                generator,
            },
            vec![],
        )
    }
    /// Derive a new purpose without advancing this stream.
    pub fn branch(&self, name: &str) -> Result<Self> {
        let mut info = self.describe();
        info.path.push(name.into());
        info.cursor = Some(0);
        Self::restore(info, vec![])
    }
    /// Inspect the resolved seed, generator, purpose and cursor.
    pub fn describe(&self) -> StreamInfo {
        self.info.clone()
    }
    pub(crate) fn restore(info: StreamInfo, axes: Vec<Axis>) -> Result<Self> {
        if info.version != INDEXED_MAPPING_VERSION
            || info.path.iter().any(String::is_empty)
            || axes.iter().any(|a| a.describe().role == Some(""))
        {
            return Err(invalid(
                "invalid stream mapping version, purpose or axis role",
            ));
        }
        Ok(Self {
            info,
            bindings: Mutex::new(axes),
            counters: Mutex::new(PlanSlot::empty()),
        })
    }
    pub(crate) fn axes(&self) -> Result<Vec<Axis>> {
        self.bindings
            .lock()
            .map(|x| x.clone())
            .map_err(|_| invalid("interrupted stream binding"))
    }
}

/// Contiguous items beginning at this offset, with a fixed component count.
pub struct Items(pub u64, pub u64);
/// A single zero-based item, component and local word.
#[derive(Clone, Copy)]
pub struct Component(pub u64, pub u64, pub u64);
/// Explicit coordinate grouping.
pub enum Coordinates {
    /// Bulk draw.
    Items(Items),
    /// One word.
    Component(Component),
}
impl From<Items> for Coordinates {
    fn from(v: Items) -> Self {
        Self::Items(v)
    }
}
impl From<Component> for Coordinates {
    fn from(v: Component) -> Self {
        Self::Component(v)
    }
}
/// Generator domain for direct reference profiles.
pub enum Namespace {
    /// A literal application code.
    Numeric(u64),
    /// A case-sensitive UTF-8 name.
    Named(String),
}
impl From<u64> for Namespace {
    fn from(v: u64) -> Self {
        Self::Numeric(v)
    }
}
impl From<&str> for Namespace {
    fn from(v: &str) -> Self {
        Self::Named(v.into())
    }
}
impl Namespace {
    fn resolve(self) -> Result<u64> {
        static NAMES: std::sync::OnceLock<Mutex<std::collections::HashMap<u64, Option<String>>>> =
            std::sync::OnceLock::new();
        let (code, name) = match self {
            Self::Numeric(v) => (v, None),
            Self::Named(s) => (
                s.bytes().fold(0xcbf29ce484222325u64, |h, b| {
                    (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
                }),
                Some(s),
            ),
        };
        let mut map = NAMES
            .get_or_init(Default::default)
            .lock()
            .map_err(|_| invalid("domain registry interrupted"))?;
        if map.get(&code).is_some_and(|x| *x != name) {
            return Err(invalid("generator domain collision"));
        }
        map.insert(code, name);
        Ok(code)
    }
}
/// Raw unsigned reference word.
pub struct Word;
impl Law<Real, crate::U64> for Word {
    const RAW: bool = true;
    fn prepare(
        self,
        _ctx: Context<'_>,
    ) -> Result<
        laws::Prepared<impl Fn(&mut engine::Words) -> Result<Scalar<Real, crate::U64>> + Sync>,
    > {
        Ok(laws::Prepared {
            host: |w: &mut engine::Words| {
                Ok(Scalar {
                    parts: [w.bits(64)? as u64],
                })
            },
            #[cfg(feature = "cuda")]
            device: None,
        })
    }
}
/// An explicitly addressed request. Positions are one-based.
pub struct Draw {
    index: u64,
    origin: Option<Vec<usize>>,
    explicit: Option<(Namespace, Coordinates)>,
}
/// A sequential request requires exclusive stream access.
pub struct Next;
impl Draw {
    /// Reuse a logical draw at any time.
    pub fn at(index: u64) -> Self {
        Self {
            index,
            origin: None,
            explicit: None,
        }
    }
    /// Explicit zero-based coordinates on a root SplitMix64 stream.
    pub fn coordinates(
        mut self,
        domain: impl Into<Namespace>,
        address: impl Into<Coordinates>,
    ) -> Self {
        self.explicit = Some((domain.into(), address.into()));
        self
    }
    /// Offset a positional partition in the original coordinate system.
    pub fn origin<const N: usize>(mut self, origin: Canonical<N>) -> Self {
        self.origin = Some(origin.0.to_vec());
        self
    }
    /// Advance once after a successful nonempty request.
    pub const NEXT: Next = Next;
}

/// The stream borrow, draw and mathematical distribution for one request.
pub struct Random<S, B, L>(pub S, pub B, pub L);

impl RandomStream {
    fn request<D: Domain, T: DType, const N: usize, R>(
        &self,
        draw: Draw,
        law: impl Law<D, T>,
        axes: &[Axis; N],
        n: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R> {
        let _scope =
            crate::accelerator::enter(crate::policy::selection(), Route::Sampling("sample_from"))?;
        let split = self.info.generator == generator::Generator::SplitMix64;
        let explicit = if let Some((domain, shape)) = draw.explicit {
            if !split
                || draw.origin.is_some()
                || !self.info.path.is_empty()
                || axes.iter().any(|a| a.set_id().is_some())
            {
                return Err(invalid(
                    "explicit coordinates require a positional SplitMix64 root",
                ));
            }
            match shape {
                Coordinates::Items(Items(first, k))
                    if k > 0 && first.checked_add(n.saturating_sub(1) as u64 / k).is_some() => {}
                Coordinates::Component(_) if N == 0 && law.raw() => {}
                _ => return Err(invalid("invalid direct coordinates")),
            }
            Some((domain.resolve()?, shape))
        } else {
            None
        };

        let origin = match draw.origin {
            None => [1; N],
            Some(v) => v.try_into().map_err(|_| invalid("origin rank mismatch"))?,
        };
        let validate = |bound: &[Axis]| -> Result<()> {
            if !bound.is_empty() && bound.len() != N {
                return Err(invalid("use a new branch for a different axis tuple"));
            }
            for (i, a) in axes.iter().enumerate() {
                if a.describe().role == Some("")
                    || origin[i] == 0
                    || origin[i].checked_add(a.len.saturating_sub(1)).is_none()
                    || a.set_id().is_some() && origin[i] != 1
                {
                    return Err(invalid("invalid origin or role"));
                }
                if let Some(b) = bound.get(i)
                    && (a.set_id() != b.set_id() || a.describe().role != b.describe().role)
                {
                    return Err(invalid("axis binding changed within a stream purpose"));
                }
            }
            Ok(())
        };
        validate(&self.axes()?)?;
        let prefix = Prefix::new(self.info.seed, &self.info.path, draw.index, N);
        let ctx = Context {
            axes,
            n,
            prefix: &prefix,
            origin: &origin,
            split: split.then_some((self.info.seed, draw.index)),
            direct: explicit.is_some(),
            path: Vec::new(),
        };
        let sample = law.prepare(ctx)?;
        #[cfg(feature = "cuda")]
        let device = {
            let replay = Runtime::active()?.bitwise_policy();
            let eligible = sample.device.filter(|&[law, _, _]| {
                !split
                    && D::COUNT == 1
                    && (T::NATIVE_FLOAT
                        || matches!(
                            T::FORMAT,
                            crate::Format::Unsigned(32 | 64) | crate::Format::Signed(32 | 64)
                        ))
                    && (law != 3 || !replay)
            });
            if crate::accelerator::required() {
                Some(eligible.ok_or_else(|| {
                    crate::policy::unsupported(
                        "no eligible GPU sampler for this law, dtype or replay policy",
                    )
                })?)
            } else {
                eligible.filter(|_| crate::accelerator::prefer_sampling::<T>(n))
            }
        };
        // The key contains the draw, but coordinate prefixes are reusable
        // until the visible axes or the partition origin change.
        let slot = {
            let mut slot = self
                .counters
                .lock()
                .map_err(|_| invalid("interrupted counter preparation"))?;
            if slot
                .current()
                .is_some_and(|x| x.data.axes != axes.as_slice() || x.data.origin != origin)
            {
                *slot = PlanSlot::empty();
            }
            slot.clone()
        };
        // Acquire the result before borrowing any reclaimable plan or
        // temporary workspace. Otherwise the budget could wait for this
        // request to release the very reservation it is holding.
        #[cfg(feature = "cuda")]
        let mut data = if device.is_some() && n != 0 {
            crate::accelerator::sample_output(n)?
        } else {
            Allocation::output(n)?
        };
        #[cfg(not(feature = "cuda"))]
        let mut data = Allocation::output(n)?;
        let mut fill = |counters: &[[u32; 3]], _generation: &Arc<()>| -> Result<()> {
            #[cfg(feature = "cuda")]
            if let Some(spec) = device {
                return crate::accelerator::sample(
                    counters,
                    _generation.clone(),
                    prefix.key,
                    spec,
                    &mut data,
                )
                .map_err(|e| crate::accelerator::result_position(e, &[], axes));
            }
            crate::cpu::blocks(&mut data, crate::cpu::GRAIN, 32, |start, chunk| {
                for (i, x) in chunk.iter_mut().enumerate() {
                    let offset = start + i;
                    let mut w = prefix.words(if split { [0; 3] } else { counters[offset] });
                    w.offset = offset;
                    if split {
                        let (domain, component) = match &explicit {
                            Some((domain, Coordinates::Items(Items(first, k)))) => (
                                *domain,
                                Component(*first + offset as u64 / k, offset as u64 % k, 0),
                            ),
                            Some((domain, Coordinates::Component(c))) => (*domain, *c),
                            None => {
                                let a = prefix.address(axes, &coords(axes, offset), &origin);
                                let read =
                                    |j: usize| u64::from_le_bytes(a[j..j + 8].try_into().unwrap());
                                (read(0), Component(read(8), read(16), 0))
                            }
                        };
                        w.split(self.info.seed, draw.index, domain, component);
                    }
                    *x = (sample.host)(&mut w)
                        .map_err(|e| e.at(coords(axes, start + i).to_vec()))?;
                }
                Ok(())
            })
        };
        if split {
            fill(&[], &Arc::new(()))?
        } else if let Some(plan) = slot
            .current()
            .filter(|p| p.data.axes == axes.as_slice() && p.data.origin == origin)
        {
            fill(&plan.data.counters, &plan.data.generation)?
        } else if n != 0 {
            let _workspace = Claim::workspace::<[[u32; 3]; 2]>(n)?;
            let mut counters = crate::storage::buffer(n)?;
            counters.resize(n, [0; 3]);
            crate::cpu::blocks(&mut counters, crate::cpu::GRAIN, 32, |start, chunk| {
                for (i, c) in chunk.iter_mut().enumerate() {
                    *c = prefix.counter(axes, coords(axes, start + i), &origin);
                }
                Ok(())
            })?;
            let mut sorted = crate::storage::buffer(n)?;
            sorted.extend_from_slice(&counters);
            sorted.sort_unstable();
            if sorted.windows(2).any(|w| w[0] == w[1]) {
                return Err(invalid("distinct entries share a generator counter"));
            }
            drop(sorted);
            let generation = Arc::new(());
            fill(&counters, &generation)?;
            if n >= 32 {
                // A recoverable plan can be evicted under memory pressure.
                let bytes = std::mem::size_of_val(counters.as_slice());
                slot.prepare(&Runtime::active()?.budget, bytes, 0, || {
                    Some(CounterPlan {
                        axes: axes.to_vec(),
                        origin: origin.to_vec(),
                        counters,
                        generation,
                    })
                });
            }
        }
        // Calls with explicit draws can overlap. Check the binding again
        // under the publication lock in case another request committed first.
        let mut bound = self
            .bindings
            .lock()
            .map_err(|_| invalid("interrupted stream binding"))?;
        validate(&bound)?;
        let result = finish(Storage::allocated(Owner::fresh(), data))?;
        if n != 0 {
            *bound = axes.to_vec();
        }
        Ok(result)
    }
}

impl<D: Domain, T: DType, const N: usize, L: Law<D, T>> Contents<D, T, N>
    for Random<&RandomStream, Draw, L>
{
    fn initialize<R>(
        self,
        axes: &[Axis; N],
        n: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R> {
        self.0.request(self.1, self.2, axes, n, finish)
    }
}
impl<D: Domain, T: DType, const N: usize, L: Law<D, T>> Contents<D, T, N>
    for Random<&mut RandomStream, Next, L>
{
    fn initialize<R>(
        self,
        axes: &[Axis; N],
        n: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R> {
        let index = self
            .0
            .info
            .cursor
            .ok_or_else(|| invalid("stream exhausted"))?;
        let value = self.0.request(Draw::at(index), self.2, axes, n, finish)?;
        if n != 0 {
            self.0.info.cursor = index.checked_add(1);
        }
        Ok(value)
    }
}

// Keep the output tied to the requested scalar. An external implementation
// must not turn Scalar::new into an unchecked conversion or arbitrary builder.
mod scalar_input {
    use super::*;
    pub trait Sealed {}
    impl<T: DType> Sealed for [Scalar<Real, T>; 1] {}
    impl<T: DType> Sealed for [Scalar<Real, T>; 2] {}
    impl<S, B, L> Sealed for Random<S, B, L> {}
}

/// Inputs to `Scalar::new`. The input determines whether construction can fail.
pub trait ScalarInput<D: Domain, T: DType>: scalar_input::Sealed {
    /// A scalar for component arrays, or a fallible scalar for a random draw.
    type Output;
    #[doc(hidden)]
    fn build(self) -> Self::Output;
}
impl<T: DType> ScalarInput<Real, T> for [Scalar<Real, T>; 1] {
    type Output = Scalar<Real, T>;
    fn build(self) -> Self::Output {
        self[0]
    }
}
impl<T: DType> ScalarInput<crate::Complex, T> for [Scalar<Real, T>; 2] {
    type Output = Scalar<crate::Complex, T>;
    fn build(self) -> Self::Output {
        Scalar {
            parts: self.map(|x| x.parts[0]),
        }
    }
}
impl<D: Domain, T: DType, S, B, L> ScalarInput<D, T> for Random<S, B, L>
where
    Self: Contents<D, T, 0>,
{
    type Output = Result<Scalar<D, T>>;
    fn build(self) -> Self::Output {
        run("scalar.new", None, T::NAME, 1, || {
            self.initialize(&[], 1, |v| Ok(v.get(0)))
        })
    }
}

use crate::{
    Calculation, Family, Matrix, Tensor, Vector, destination::Slot, family::MemberType,
    runtime::run,
};
fn sample<D: Domain, T: DType, const N: usize>(
    source: &Tensor<D, T, N>,
    request: impl Contents<D, T, N>,
    same: bool,
) -> Result<Tensor<D, T, N>> {
    let n = source.storage.len;
    run(
        "sample_from",
        Some(source.storage.id.observe()),
        T::NAME,
        n,
        || {
            request.initialize(&source.axes, n, |mut storage| {
                storage.id = source.identity(same);
                Ok(Tensor {
                    axes: source.axes.clone(),
                    lineage: source.lineage.clone(),
                    storage,
                })
            })
        },
    )
}
impl<D: Domain, T: DType, const N: usize, S: Slot<Tensor<D, T, N>>>
    Calculation<Tensor<D, T, N>, S>
{
    /// Sample independent entries on the existing axes.
    pub fn sample_from<A, B, L>(
        self,
        request: Random<A, B, L>,
    ) -> Result<Calculation<Tensor<D, T, N>, S::Next>>
    where
        Random<A, B, L>: Contents<D, T, N>,
    {
        self.step(Route::Sampling("sample_from"), |x| {
            sample(x, request, S::SAME)
        })
    }
}
impl<D: Domain, T: DType, S: Slot<Vector<D, T>>> Calculation<Vector<D, T>, S> {
    /// Sample the visible vector components.
    pub fn sample_from<A, B, L>(
        self,
        request: Random<A, B, L>,
    ) -> Result<Calculation<Vector<D, T>, S::Next>>
    where
        Random<A, B, L>: Contents<D, T, 1>,
    {
        self.step(Route::Sampling("sample_from"), |x| {
            Ok(Vector::wrap(sample(&x.data, request, S::SAME)?))
        })
    }
}
impl<D: Domain, T: DType, S: Slot<Matrix<D, T>>> Calculation<Matrix<D, T>, S> {
    /// Refresh independent components, retaining only declarations still satisfied.
    pub fn sample_from<A, B, L>(
        self,
        request: Random<A, B, L>,
    ) -> Result<Calculation<Matrix<D, T>, S::Next>>
    where
        Random<A, B, L>: Contents<D, T, 2>,
    {
        self.step(Route::Sampling("sample_from"), |x| {
            let mut result = Matrix::wrap(sample(&x.data, request, S::SAME)?, x.properties);
            result.refresh();
            Ok(result)
        })
    }
}
impl<M: MemberType, const N: usize, S: Slot<Family<M, N>>> Calculation<Family<M, N>, S> {
    /// Sample the existing membership and component axes.
    pub fn sample_from<A, B, L>(
        self,
        request: Random<A, B, L>,
    ) -> Result<Calculation<Family<M, N>, S::Next>>
    where
        Random<A, B, L>: Contents<M::D, M::T, N>,
    {
        self.step(Route::Sampling("sample_from"), |x| {
            Ok(x.inherited(sample(&x.data, request, S::SAME)?))
        })
    }
}

impl<D: Domain, T: DType, const N: usize>
    Calculation<crate::ViewMut<'_, D, T, N>, &mut crate::ViewMut<'_, D, T, N>>
{
    /// Sample only visible entries. Publish after all validation and draws succeed.
    pub fn sample_from<A, B, L>(self, request: Random<A, B, L>) -> Result<Self>
    where
        Random<A, B, L>: Contents<D, T, N>,
    {
        let _scope = self.enter(Route::Sampling("sample_from"))?;
        let view = &mut *self.slot;
        let axes = view.plan.axes.clone();
        request.initialize(&axes, crate::index::length(&axes)?, |data| {
            crate::view::commit(
                view.storage,
                data.iter()
                    .enumerate()
                    .map(|(i, x)| (view.plan.resolve(i), x)),
            )?;
            crate::slices::refresh_parents(view);
            Ok(())
        })?;
        Ok(self)
    }
}
