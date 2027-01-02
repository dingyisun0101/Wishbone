//! Stateful reference profiles. A successful request commits all lanes at once.
use super::*;
use crate::accelerator::Route;
use crate::{index::length, *};
use rand::{Rng, SeedableRng, TryRng, rngs::SmallRng};
use rand_chacha::{ChaCha8Rng, ChaCha12Rng, ChaCha20Rng};
use rand_distr::Distribution;
use rand_pcg::{Pcg64, Pcg64Mcg};
use serde::{Deserialize, Serialize};
use std::convert::Infallible;

/// Versioned stateful engine.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Serialize, Deserialize)]
pub enum Native {
    /// PCG XSL RR 128/64.
    Pcg,
    /// Multiplicative PCG.
    Mcg,
    /// SmallRng with a 64-bit target.
    Small,
    /// Eight-round ChaCha.
    Eight,
    /// Twelve-round ChaCha.
    Twelve,
    /// Twenty-round ChaCha.
    Twenty,
}
impl generator::Generator {
    /// PCG64.
    pub const PCG64: Native = Native::Pcg;
    /// PCG64-MCG.
    pub const PCG64_MCG: Native = Native::Mcg;
    /// SmallRng.
    pub const SMALL_RNG: Native = Native::Small;
    /// ChaCha8.
    pub const CHACHA8: Native = Native::Eight;
    /// ChaCha12.
    pub const CHACHA12: Native = Native::Twelve;
    /// ChaCha20.
    pub const CHACHA20: Native = Native::Twenty;
}
/// Engine settings and continuation cursor. The snapshot also carries each complete lane.
#[derive(Clone, Debug, Serialize, Deserialize, PartialEq, Eq)]
pub struct NativeInfo {
    /// Selected engine.
    pub engine: Native,
    /// Resolved seed of the lane initializer.
    pub seed: u64,
    /// Completed nonempty requests.
    pub requests: u64,
    /// Sequence and distribution implementation.
    pub version: String,
}
const VERSION: &str = "v1/64/rand-0.10.4/pcg-0.10.3/chacha-0.10.0/distr-0.6.0";
/// Stateful sequential sampling with 32 logical lanes.
#[derive(Clone, Serialize, Deserialize)]
pub struct NativeStream {
    info: NativeInfo,
    lanes: Vec<Lane>,
}
#[derive(Clone, Serialize, Deserialize)]
enum Lane {
    Pcg(Pcg64),
    Mcg(Pcg64Mcg),
    Small([u64; 4]),
    Eight(ChaCha8Rng),
    Twelve(ChaCha12Rng),
    Twenty(ChaCha20Rng),
}
// State-explicit xoshiro256++ for SmallRng checkpoints. The seed bytes come from
// the same master as the library implementation, including its all-zero handling.
fn small(s: &mut [u64; 4]) -> u64 {
    let value = s[0].wrapping_add(s[3]).rotate_left(23).wrapping_add(s[0]);
    let t = s[1] << 17;
    s[2] ^= s[0];
    s[3] ^= s[1];
    s[1] ^= s[2];
    s[0] ^= s[3];
    s[2] ^= t;
    s[3] = s[3].rotate_left(45);
    value
}
macro_rules! delegate {
    ($this:expr,$op:ident,$s:ident,$expr:expr) => {
        match $this {
            Lane::Pcg(r) => r.$op(),
            Lane::Mcg(r) => r.$op(),
            Lane::Small($s) => $expr,
            Lane::Eight(r) => r.$op(),
            Lane::Twelve(r) => r.$op(),
            Lane::Twenty(r) => r.$op(),
        }
    };
}
impl TryRng for Lane {
    type Error = Infallible;
    fn try_next_u32(&mut self) -> std::result::Result<u32, Infallible> {
        Ok(delegate!(self, next_u32, s, (small(s) >> 32) as u32))
    }
    fn try_next_u64(&mut self) -> std::result::Result<u64, Infallible> {
        Ok(delegate!(self, next_u64, s, small(s)))
    }
    fn try_fill_bytes(&mut self, dst: &mut [u8]) -> std::result::Result<(), Infallible> {
        for chunk in dst.chunks_mut(8) {
            chunk.copy_from_slice(&self.next_u64().to_le_bytes()[..chunk.len()])
        }
        Ok(())
    }
}
impl NativeStream {
    /// Initialize each lane from the same ordered SmallRng master as the reference.
    pub fn new(engine: Native, seed: Seed) -> Result<Self> {
        if usize::BITS != 64 {
            return Err(policy::unsupported("native v1 requires a 64-bit target"));
        }
        let seed = RandomStream::new(seed)?.info.seed;
        let mut master = SmallRng::seed_from_u64(seed);
        let lanes = (0..32)
            .map(|_| match engine {
                Native::Pcg => Lane::Pcg(Pcg64::from_rng(&mut master)),
                Native::Mcg => Lane::Mcg(Pcg64Mcg::from_rng(&mut master)),
                Native::Small => Lane::Small(std::array::from_fn(|_| master.next_u64())),
                Native::Eight => Lane::Eight(ChaCha8Rng::from_rng(&mut master)),
                Native::Twelve => Lane::Twelve(ChaCha12Rng::from_rng(&mut master)),
                Native::Twenty => Lane::Twenty(ChaCha20Rng::from_rng(&mut master)),
            })
            .collect();
        let stream = Self {
            info: NativeInfo {
                engine,
                seed,
                requests: 0,
                version: VERSION.into(),
            },
            lanes,
        };
        stream.validate()?;
        Ok(stream)
    }
    /// Inspect the concrete generator profile.
    pub fn describe(&self) -> NativeInfo {
        self.info.clone()
    }
    pub(crate) fn validate(&self) -> Result<()> {
        if usize::BITS != 64
            || self.info.version != VERSION
            || self.lanes.len() != 32
            || self.lanes.iter().any(|lane| match lane {
                Lane::Small(s) => *s == [0; 4] || self.info.engine != Native::Small,
                Lane::Pcg(_) => self.info.engine != Native::Pcg,
                Lane::Mcg(_) => self.info.engine != Native::Mcg,
                Lane::Eight(_) => self.info.engine != Native::Eight,
                Lane::Twelve(_) => self.info.engine != Native::Twelve,
                Lane::Twenty(_) => self.info.engine != Native::Twenty,
            })
        {
            return Err(invalid("native lane or version mismatch"));
        }
        Ok(())
    }
}
trait NativeLaw<D: Domain, T: DType> {
    fn native(self) -> Result<impl Fn(&mut Lane) -> Result<Scalar<D, T>> + Sync>;
}
macro_rules! real_law {
    ($t:ty,$f:ty) => {
        impl NativeLaw<Real, $t> for Uniform<Scalar<Real, $t>> {
            fn native(self) -> Result<impl Fn(&mut Lane) -> Result<Scalar<Real, $t>> + Sync> {
                let (Included(lo), Excluded(hi)) = (self.0, self.1) else {
                    return Err(invalid("native real uniform requires [a,b)"));
                };
                let dist = rand_distr::Uniform::new(lo.parts[0], hi.parts[0])
                    .map_err(|_| invalid("invalid native interval"))?;
                Ok(move |lane: &mut Lane| {
                    let x = dist.sample(lane);
                    if !(lo.parts[0]..hi.parts[0]).contains(&x) {
                        return Err(invalid("sample outside native interval"));
                    }
                    Ok(Scalar { parts: [x] })
                })
            }
        }
        impl NativeLaw<Real, $t> for Normal<Scalar<Real, $t>, StandardDeviation<Scalar<Real, $t>>> {
            fn native(self) -> Result<impl Fn(&mut Lane) -> Result<Scalar<Real, $t>> + Sync> {
                let mu = self.0.parts[0];
                let s = self.1.0.parts[0];
                if !mu.is_finite() || !s.is_finite() || s < 0.0 {
                    return Err(invalid("invalid native normal"));
                }
                let dist =
                    rand_distr::Normal::new(mu, s).map_err(|_| invalid("invalid native normal"))?;
                Ok(move |lane: &mut Lane| {
                    let x = if s == 0.0 { mu } else { dist.sample(lane) };
                    if !x.is_finite() {
                        return Err(Error::capacity("native normal"));
                    }
                    Ok(Scalar { parts: [x] })
                })
            }
        }
        impl<D: Domain, T: DType> NativeLaw<D, T> for Bernoulli<Scalar<Real, $t>> {
            fn native(self) -> Result<impl Fn(&mut Lane) -> Result<Scalar<D, T>> + Sync> {
                let dist = rand_distr::Bernoulli::new(f64::from(self.0.parts[0]))
                    .map_err(|_| invalid("invalid probability"))?;
                Ok(move |lane: &mut Lane| {
                    Ok(if dist.sample(lane) {
                        Scalar::one()
                    } else {
                        Scalar::zero()
                    })
                })
            }
        }
    };
}
real_law!(F32, f32);
real_law!(F64, f64);
macro_rules! integer_law{
 ($($t:ty),*)=>{$(
 impl NativeLaw<Real,$t> for Uniform<Scalar<Real,$t>>{
 fn native(self)->Result<impl Fn(&mut Lane)->Result<Scalar<Real,$t>>+Sync>{
 let (Included(lo),Included(hi))=(self.0,self.1) else{return Err(invalid("native integer uniform requires [a,b]"))};
 let dist=rand_distr::Uniform::new_inclusive(lo.parts[0],hi.parts[0]).map_err(|_|invalid("invalid native interval"))?;
 Ok(move|lane:&mut Lane|Ok(Scalar{parts:[dist.sample(lane)]}))
 }
 }
 )*};
}
integer_law!(U8, U16, U32, U64, U128, I8, I16, I32, I64, I128, Usize);
impl<D: Domain, T: DType, L: NativeLaw<D, T>, const N: usize> Contents<D, T, N>
    for Random<&mut NativeStream, Next, L>
{
    fn initialize<R>(
        self,
        axes: &[Axis; N],
        n: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R> {
        let _scope = accelerator::enter(policy::selection(), Route::Host("sample_from"))?;
        if policy::selection().is_some_and(|p| p.required()) {
            return Err(policy::unsupported("native profile is CPU only"));
        }
        let sample = self.2.native()?;
        let mut data = Allocation::output(n)?;
        if n == 0 {
            return finish(Storage::allocated(Owner::fresh(), data));
        }
        let requests = self
            .0
            .info
            .requests
            .checked_add(1)
            .ok_or_else(|| invalid("native cursor exhausted"))?;
        let mut lanes = self.0.lanes.clone();
        let chunk = n.div_ceil(32);
        let labelled = axes.iter().any(|a| a.set_id().is_some());
        let orders: Vec<_> = axes
            .iter()
            .map(|a| {
                if a.set_id().is_some() {
                    finite::order(a)
                } else {
                    Vec::new()
                }
            })
            .collect();
        let visible = |p| {
            if !labelled {
                return p;
            }
            let c = coords(axes, p);
            (0..N).fold(0, |j, i| {
                j * axes[i].len + orders[i].get(c[i] - 1).copied().unwrap_or(c[i] - 1)
            })
        };
        if length(axes)? != n {
            return Err(invalid("native shape mismatch"));
        }
        let mut tasks: Vec<_> = lanes.iter_mut().zip(data.chunks_mut(chunk)).collect();
        cpu::blocks(&mut tasks, 1, chunk.saturating_mul(32), |first, block| {
            for (j, (rng, slice)) in block.iter_mut().enumerate() {
                for (k, dst) in slice.iter_mut().enumerate() {
                    *dst = sample(rng).map_err(|e| {
                        e.at(coords(axes, visible((first + j) * chunk + k)).to_vec())
                    })?;
                }
            }
            Ok(())
        })?;
        if labelled {
            let mut out = Allocation::output(n)?;
            for (i, &v) in data.iter().enumerate() {
                out[visible(i)] = v
            }
            data = out;
        }
        let result = finish(Storage::allocated(Owner::fresh(), data))?;
        self.0.lanes = lanes;
        self.0.info.requests = requests;
        Ok(result)
    }
}
