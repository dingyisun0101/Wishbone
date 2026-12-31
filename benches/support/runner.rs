//! A case owns its complete state. Initialization, first use and recurring
//! work have disjoint timing boundaries. Correctness gates all emitted samples.
use serde_json::json;
use std::{hint::black_box, time::Instant};
use wishbone::{
    Result,
    prelude::*,
    runtime::{CRITICAL, Collection},
};
use zerocopy::IntoBytes;
pub static STARTUP: std::sync::OnceLock<(u128, u128)> = std::sync::OnceLock::new();
// Choose the same permitted core across fresh processes on heterogeneous
// Linux hosts. Missing frequency information leaves scheduling unchanged.
#[derive(Default)]
struct Caller {
    cpu: Option<usize>,
    #[cfg(target_os = "linux")]
    prior: Option<rustix::thread::CpuSet>,
}
impl Caller {
    fn place() -> Self {
        #[cfg(target_os = "linux")]
        if let Some(p) = Self::linux() {
            return p;
        }
        Self::default()
    }
    #[cfg(target_os = "linux")]
    fn linux() -> Option<Self> {
        use rustix::thread::{CpuSet, sched_getaffinity, sched_setaffinity};
        let prior = sched_getaffinity(None).ok()?;
        let mut fastest = None;
        for id in (0..CpuSet::MAX_CPU).filter(|&i| prior.is_set(i)) {
            let path = format!("/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq");
            let clock = std::fs::read_to_string(path)
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?;
            if fastest.is_none_or(|(peak, _)| clock > peak) {
                fastest = Some((clock, id));
            }
        }
        let (_, id) = fastest?;
        let mut mask = CpuSet::new();
        mask.set(id);
        sched_setaffinity(None, &mask).ok()?;
        Some(Self {
            cpu: Some(id),
            prior: Some(prior),
        })
    }
}
#[cfg(target_os = "linux")]
impl Drop for Caller {
    fn drop(&mut self) {
        if let Some(mask) = &self.prior {
            rustix::thread::sched_setaffinity(None, mask)
                .expect("restore benchmark caller affinity");
        }
    }
}
fn rss_peak() -> Option<u64> {
    std::fs::read_to_string("/proc/self/status")
        .ok()?
        .lines()
        .find_map(|s| {
            s.strip_prefix("VmHWM:")?
                .split_whitespace()
                .next()?
                .parse::<u64>()
                .ok()
        })?
        .checked_mul(1024)
}

#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Case {
    Add,
    Dot,
    ComplexDotF32,
    ComplexDotF64,
    ComplexSumF32,
    ComplexSumF64,
    ComplexProductF32,
    ComplexProductF64,
    ComplexNormF32,
    ComplexNormF64,
    ComplexAddF32,
    ComplexAddF64,
    ComplexMulF32,
    ComplexMulF64,
    ComplexScaleF32,
    ComplexScaleF64,
    Dense,
    DenseF32,
    BatchF64,
    BatchComplexF32,
    BatchMvF64,
    BatchMvComplexF32,
    ComplexF32,
    ComplexF64,
    Transpose,
    Adjoint,
    Strided,
    Family,
    Scale,
    Sum,
    Min,
    Max,
    Product,
    Norm,
    Normalize,
    MemberDot,
    Cross,
    Sparse,
    Particles,
    Field,
    Stencil,
    Convolution,
    Map,
    Contract,
    Convert,
    Gather,
    AxisSum,
    AxisProduct,
    AxisMin,
    AxisMax,
    MixedSum,
    Graph,
    Checkpoint,
}
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Backend {
    Wishbone,
    Rust,
    Ndarray,
}
#[derive(Clone, Copy, Debug)]
pub enum Profile {
    Ordered,
    Cpu,
    Faer,
    RustCsr,
    RustStencil,
    Transpose,
    CuSparse,
    CuSparsePinned,
    Gpu,
    GpuOrdered,
    CuBlas,
    CuBlasReuse,
    CuBlasPinned,
    Automatic,
}
#[derive(Clone, Copy, Debug)]
pub enum Size {
    Small,
    Medium,
    Large,
    Stream,
    Rows(usize),
    Matrix(usize, usize),
}
impl Case {
    pub const ALL: [Self; 53] = [
        Self::Add,
        Self::Dot,
        Self::ComplexDotF32,
        Self::ComplexDotF64,
        Self::ComplexSumF32,
        Self::ComplexSumF64,
        Self::ComplexProductF32,
        Self::ComplexProductF64,
        Self::ComplexNormF32,
        Self::ComplexNormF64,
        Self::ComplexAddF32,
        Self::ComplexAddF64,
        Self::ComplexMulF32,
        Self::ComplexMulF64,
        Self::ComplexScaleF32,
        Self::ComplexScaleF64,
        Self::Dense,
        Self::DenseF32,
        Self::BatchF64,
        Self::BatchComplexF32,
        Self::BatchMvF64,
        Self::BatchMvComplexF32,
        Self::ComplexF32,
        Self::ComplexF64,
        Self::Transpose,
        Self::Adjoint,
        Self::Strided,
        Self::Family,
        Self::Scale,
        Self::Sum,
        Self::Min,
        Self::Max,
        Self::Product,
        Self::Norm,
        Self::Normalize,
        Self::MemberDot,
        Self::Cross,
        Self::Sparse,
        Self::Particles,
        Self::Field,
        Self::Stencil,
        Self::Convolution,
        Self::Map,
        Self::Contract,
        Self::Convert,
        Self::Gather,
        Self::AxisSum,
        Self::AxisProduct,
        Self::AxisMin,
        Self::AxisMax,
        Self::MixedSum,
        Self::Graph,
        Self::Checkpoint,
    ];
    pub fn parse(text: &str) -> std::result::Result<Self, &'static str> {
        Self::ALL
            .into_iter()
            .find(|c| format!("{c:?}").eq_ignore_ascii_case(text))
            .ok_or("unknown case")
    }
    pub fn backends(self) -> &'static [Backend] {
        use Backend::*;
        match self {
            Self::Add
            | Self::Dot
            | Self::ComplexDotF32
            | Self::ComplexDotF64
            | Self::ComplexSumF32
            | Self::ComplexSumF64
            | Self::ComplexProductF32
            | Self::ComplexProductF64
            | Self::ComplexNormF32
            | Self::ComplexNormF64
            | Self::ComplexAddF32
            | Self::ComplexAddF64
            | Self::ComplexMulF32
            | Self::ComplexMulF64
            | Self::ComplexScaleF32
            | Self::ComplexScaleF64
            | Self::Dense
            | Self::DenseF32
            | Self::BatchF64
            | Self::BatchComplexF32
            | Self::BatchMvF64
            | Self::BatchMvComplexF32
            | Self::ComplexF32
            | Self::ComplexF64
            | Self::Transpose
            | Self::Adjoint
            | Self::Strided
            | Self::Family
            | Self::Scale
            | Self::Sum
            | Self::Min
            | Self::Max
            | Self::Product
            | Self::Norm
            | Self::Normalize
            | Self::MemberDot
            | Self::Cross
            | Self::Particles
            | Self::Field
            | Self::Stencil
            | Self::Convolution
            | Self::Map
            | Self::Convert
            | Self::Gather
            | Self::AxisSum
            | Self::AxisProduct
            | Self::AxisMin
            | Self::AxisMax
            | Self::MixedSum
            | Self::Contract => &[Rust, Ndarray, Wishbone],
            Self::Sparse | Self::Graph => &[Rust, Wishbone],
            Self::Checkpoint if cfg!(target_endian = "little") => &[Rust, Wishbone],
            Self::Checkpoint => &[Wishbone],
        }
    }
}
impl Backend {
    pub fn parse(text: &str) -> std::result::Result<Self, &'static str> {
        match text {
            "wishbone" => Ok(Self::Wishbone),
            "rust" => Ok(Self::Rust),
            "ndarray" => Ok(Self::Ndarray),
            _ => Err("unknown backend"),
        }
    }
}
impl Size {
    pub fn parse(text: &str) -> std::result::Result<Self, &'static str> {
        match text {
            "small" => Ok(Self::Small),
            "medium" => Ok(Self::Medium),
            "large" => Ok(Self::Large),
            "stream" => Ok(Self::Stream),
            t if t.starts_with("rows=") => t[5..]
                .parse::<usize>()
                .ok()
                .filter(|&n| (3..=2_097_152).contains(&n) && n.checked_mul(n).is_some())
                .map(Self::Rows)
                .ok_or("use rows=3 through rows=2097152 with addressable logical length"),
            t if t.contains('x') => {
                let error = "use ROWSxCOLUMNS with 1 through 16777216 cells";
                let (r, c) = t.split_once('x').ok_or(error)?;
                let r = r.parse::<usize>().map_err(|_| error)?;
                let c = c.parse::<usize>().map_err(|_| error)?;
                if !(1..=16_777_216).contains(&r.saturating_mul(c)) {
                    return Err(error);
                }
                Ok(Self::Matrix(r, c))
            }
            _ => Err("unknown size"),
        }
    }
}
#[derive(Debug)]
pub struct Trial {
    pub case: Case,
    pub backend: Backend,
    pub profile: Profile,
    pub size: Size,
    pub measure: Option<(usize, usize)>,
}
impl Trial {
    pub fn extent(&self, options: [usize; 3]) -> usize {
        match self.size {
            Size::Small => options[0],
            Size::Medium => options[1],
            Size::Large => options[2],
            Size::Rows(n) | Size::Matrix(n, _) => n,
            // Two 400 MiB vectors plus an uneven tail. Only available for add.
            Size::Stream => 100 * 1024 * 1024 + 3,
        }
    }

    /// Small checks perform no timed loop. Every measured sample uses freshly
    /// prepared state and one validated first step. Keep the final output for verification.
    pub fn run<S, O>(
        &self,
        shape: &[usize],
        setup: impl Fn() -> Result<S>,
        mut step: impl FnMut(&mut S) -> Result<O>,
        check: impl Fn(&S, O, usize) -> Result<()>,
    ) -> Result<()> {
        let Some((steps, samples)) = self.measure else {
            let mut state = setup()?;
            for i in 1..=3 {
                let output = step(&mut state)?;
                check(&state, output, i)?;
            }
            println!("checked {:?} {:?} {shape:?}", self.case, self.backend);
            return Ok(());
        };
        let rt = Runtime::current()?;
        let control = std::env::var("WB_CONTROL").unwrap_or_default();
        if !control.is_empty() {
            assert!(
                cfg!(wishbone_measure)
                    && matches!(self.profile, Profile::Cpu)
                    && matches!(control.as_str(), "direct" | "fixed")
            );
        }
        #[cfg(wishbone_measure)]
        let direct = control == "direct";
        let audit_memory = std::env::var_os("WISHBONE_MEMORY_AUDIT").is_some();
        let mut results = Vec::new();
        let mut durations = Vec::new();
        let mut placement = None;
        let mut warmup_ns = 0;
        for _ in 0..samples {
            let previous_trials = total_trials(&rt.statistics());
            let start = Instant::now();
            let mut state = setup()?;
            let setup_ns = start.elapsed().as_nanos();
            let start = Instant::now();
            let first = step(black_box(&mut state))?;
            let first_ns = start.elapsed().as_nanos();
            check(&state, first, 1)?;
            // Let every backend build its team with the full inherited mask.
            // Only the submitting thread is placed for sustained work.
            placement.get_or_insert_with(|| {
                let caller = Caller::place();
                // A short process can finish a whole series at the idle CPU
                // frequency. Warm the caller without executing any model step.
                let tick = Instant::now();
                while tick.elapsed() < std::time::Duration::from_millis(15) {
                    for _ in 0..128 {
                        std::hint::spin_loop();
                    }
                }
                warmup_ns = tick.elapsed().as_nanos();
                caller
            });
            let before = rt.statistics();
            let (initial_count, initial_cost) = total_trials(&before);
            #[cfg(wishbone_measure)]
            let initial_overrun_ns = wishbone::measurement::take_overrun_ns();
            #[cfg(not(wishbone_measure))]
            let initial_overrun_ns = None::<u128>;
            #[cfg(wishbone_measure)]
            wishbone::measurement::direct(direct);
            let start = Instant::now();
            for _ in 1..steps {
                black_box(step(black_box(&mut state))?);
            }
            let last = black_box(step(black_box(&mut state))?);
            let elapsed = start.elapsed().as_nanos();
            #[cfg(wishbone_measure)]
            wishbone::measurement::direct(false);
            let stats = rt.statistics().since(&before)?;
            // Validate the resulting trajectory outside the timed interval.
            check(&state, last, steps + 1)?;
            let details = if stats.config().minimum_severity == CRITICAL {
                // A checked, successful series has no critical messages.
                assert!(stats.operations().next().is_none());
                None
            } else if stats.config().collection == Collection::DISABLED {
                None
            } else {
                // Read the existing runtime counters after the timed interval.
                // Durations are inclusive and can overlap for nested calls.
                let mut elapsed_by_operation = std::collections::BTreeMap::new();
                let mut counts = [0u128; 14];
                for (_, operation, _, r) in stats.operations() {
                    *elapsed_by_operation.entry(operation).or_insert(0u128) += r.elapsed.as_nanos();
                    counts[0] += u128::from(r.calls);
                    counts[1] += u128::from(r.parallel);
                    counts[2] += u128::from(r.simd);
                    counts[3] += u128::from(r.layout_changes);
                    counts[4] += r.reserved_bytes;
                    counts[5] += u128::from(r.gpu);
                    counts[6] += u128::from(r.blas);
                    counts[7] += r.upload_bytes;
                    counts[8] += r.download_bytes;
                    counts[9] += u128::from(r.faer);
                    counts[10] += r.memory_wait.as_nanos();
                    counts[11] += r.layout_output_bytes;
                    counts[12] += u128::from(r.trials);
                    counts[13] += r.trial_cost.as_nanos();
                }
                #[cfg(wishbone_measure)]
                let overrun_ns = wishbone::measurement::take_overrun_ns();
                #[cfg(not(wishbone_measure))]
                let overrun_ns = None::<u128>;
                Some(json!({
                    "trials":counts[12], "trial_cost_ns":counts[13], "overrun_ns":overrun_ns,
                    "initial_overrun_ns":initial_overrun_ns,
                    "initial_trials":initial_count - previous_trials.0,
                    "initial_trial_cost_ns":initial_cost - previous_trials.1,
                    "calls":counts[0], "parallel":counts[1], "simd":counts[2],
                    "layout_changes":counts[3], "reserved_bytes":counts[4],
                    "elapsed_by_operation_ns":elapsed_by_operation,
                    "gpu":counts[5],"blas":counts[6],"faer":counts[9],
                    "upload_bytes":counts[7],"download_bytes":counts[8],
                    "memory_wait_ns":counts[10],"layout_output_bytes":counts[11],
                }))
            };
            durations.push(elapsed);
            let live = audit_memory.then(|| rt.memory_usage().0);
            drop(state);
            let retained = audit_memory.then(|| rt.memory_usage().0);
            results.push(json!({"setup_ns":setup_ns,"first_ns":first_ns,"recurring_ns":elapsed,"operations":details,
                "payload_live_bytes":live,"payload_after_drop_bytes":retained}));
        }
        #[cfg(wishbone_measure)]
        let plan = if !control.is_empty() {
            let mut state = setup()?;
            let first = step(&mut state)?;
            check(&state, first, 1)?;
            wishbone::measurement::direct(direct);
            wishbone::measurement::begin();
            let next = step(&mut state)?;
            let audit = wishbone::measurement::end();
            wishbone::measurement::direct(false);
            check(&state, next, 2)?;
            Some(audit)
        } else {
            None
        };
        #[cfg(not(wishbone_measure))]
        let plan: Option<()> = None;
        durations.sort_unstable();
        let median = (durations[(samples - 1) / 2] + durations[samples / 2]) as f64 / 2.0;
        let dtype = if matches!(
            self.case,
            Case::ComplexF32
                | Case::BatchComplexF32
                | Case::BatchMvComplexF32
                | Case::Adjoint
                | Case::ComplexDotF32
                | Case::ComplexSumF32
                | Case::ComplexProductF32
                | Case::ComplexNormF32
                | Case::ComplexAddF32
                | Case::ComplexMulF32
                | Case::ComplexScaleF32
        ) {
            "complex f32"
        } else if matches!(
            self.case,
            Case::ComplexF64
                | Case::ComplexDotF64
                | Case::ComplexSumF64
                | Case::ComplexProductF64
                | Case::ComplexNormF64
                | Case::ComplexAddF64
                | Case::ComplexMulF64
                | Case::ComplexScaleF64
        ) {
            "complex f64"
        } else if matches!(self.case, Case::Add | Case::DenseF32) {
            "real f32"
        } else if self.case == Case::Convert {
            "real f64 to real f32"
        } else {
            "real f64"
        };
        let size = match self.size {
            Size::Rows(n) => format!("rows={n}"),
            Size::Matrix(r, c) => format!("{r}x{c}"),
            other => format!("{other:?}"),
        };
        let reference = match self.profile {
            Profile::Faer => Some("faer"),
            Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned => Some("cuBLAS"),
            Profile::Transpose => Some("transpose"),
            Profile::RustCsr => Some("Rust CSR"),
            Profile::RustStencil => Some("Rust stencil"),
            Profile::CuSparse | Profile::CuSparsePinned => Some("cuSPARSE"),
            _ => None,
        };
        let wishbone = self.backend == Backend::Wishbone && reference.is_none();
        // Query only after the last sample. The CUDA numerical workspace only
        // grows on a successful run. It excludes driver and library metadata.
        // A device query on a CPU-only run would initialize a new fleet.
        let devices = if audit_memory
            && wishbone
            && matches!(
                self.profile,
                Profile::Automatic | Profile::Gpu | Profile::GpuOrdered
            ) {
            Some(
                rt.gpu_usage()?
                    .into_iter()
                    .map(|g| {
                        json!({
                            "device":g.device.ordinal(), "units":g.units,
                            "physical_units":g.device.units(), "physical_bytes":g.device.memory(),
                            "peak_bytes":g.allocated, "capacity_bytes":g.capacity,
                        })
                    })
                    .collect::<Vec<_>>(),
            )
        } else {
            None
        };
        println!(
            "{}",
            json!({
                "case":format!("{:?}",self.case),"shape":shape,"backend":reference.map_or_else(||format!("{:?}",self.backend),str::to_owned),
                "profile":format!("{:?}",self.profile),
                "control":control,"audit":plan,"peak_rss_bytes":rss_peak(),
                "entry_to_setup_ns":STARTUP.get().unwrap().0,"runtime_init_ns":STARTUP.get().unwrap().1,
                "size":size,"dtype":dtype,"workers":rt.cpu_threads(),
                "caller_warmup_ns":warmup_ns,
                "caller_cpu":placement.as_ref().and_then(|p|p.cpu),
                "minimum_severity":format!("{:?}",rt.statistics().config().minimum_severity),
                "collection":format!("{:?}",rt.statistics().config().collection),"wishbone_bitwise":wishbone.then_some(rt.statistics().config().bitwise),
                "steps":steps,"samples":results,"median_recurring_ns":median,
                "min_recurring_ns":durations[0],"max_recurring_ns":durations[samples-1],
                "steps_per_second":1e9*steps as f64/median,
                "wishbone_peak_payload_bytes":wishbone.then(||rt.memory_usage().1),
                "devices":devices,
                "target":std::env::consts::ARCH,"os":std::env::consts::OS,
                "package":env!("CARGO_PKG_VERSION"),"debug_assertions":cfg!(debug_assertions),
                "compiled_features":{
                    "sse2":cfg!(target_feature="sse2"), "avx":cfg!(target_feature="avx"),
                    "avx2":cfg!(target_feature="avx2"), "fma":cfg!(target_feature="fma"),
                    "neon":cfg!(target_feature="neon"),"simd128":cfg!(target_feature="simd128")
                },
            })
        );
        Ok(())
    }
}

fn total_trials(stats: &wishbone::runtime::Statistics) -> (u64, u128) {
    stats.operations().fold((0, 0), |(n, t), (_, _, _, r)| {
        (n + r.trials, t + r.trial_cost.as_nanos())
    })
}

/// Fixtures use exact small integers. Native inputs and wrapped inputs are
/// constructed independently from the same deterministic sequence of keys.
pub type Number = Scalar<Real, F64>;
pub fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}
pub fn key(i: usize) -> usize {
    (i.wrapping_mul(17) ^ (i / 7) ^ (i / 31)) % 5
}
pub fn value(i: usize) -> f64 {
    [-2., -1., 0., 1., 2.][key(i)]
}
pub fn numbers(n: usize) -> Result<Vec<Number>> {
    let table = [
        scalar!(Real, F64, -2.0)?,
        scalar!(Real, F64, -1.0)?,
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
    ];
    Ok((0..n).map(|i| table[key(i)]).collect())
}
pub fn native(n: usize) -> Vec<f64> {
    (0..n).map(value).collect()
}
pub fn real(x: Number) -> f64 {
    f64::from_ne_bytes(x.as_bytes().try_into().unwrap())
}
pub fn verify<const N: usize>(x: Tensor<Real, F64, N>, expected: &[f64]) {
    let (storage, _) = x.into_storage();
    assert_eq!(storage.describe().length, expected.len());
    for (actual, &target) in storage.iter().zip(expected) {
        assert_eq!(real(actual), target);
    }
}

/// Direct references either return a fresh Vec on every step or reuse a
/// page-locked allocation. Initialization belongs to sample setup.
#[cfg(feature = "cuda")]
pub struct Readback<T = f64> {
    locked: Option<wishbone_cuda::Pinned<T>>,
    len: usize,
}
#[cfg(feature = "cuda")]
impl<T: Copy + zerocopy::FromBytes + IntoBytes + zerocopy::Immutable> Readback<T> {
    pub fn new(profile: Profile, engine: &mut wishbone_cuda::Engine, len: usize) -> Self {
        Self {
            locked: matches!(profile, Profile::CuBlasPinned | Profile::CuSparsePinned).then(|| {
                engine
                    .pinned(len * size_of::<T>())
                    .unwrap()
                    .typed()
                    .unwrap()
            }),
            len,
        }
    }
    pub fn target<'a>(&'a mut self, out: &'a mut Vec<T>) -> wishbone_cuda::Target<'a, T> {
        if let Some(block) = self.locked.take() {
            let fresh = block.recycle().typed().unwrap();
            wishbone_cuda::Target::Locked(self.locked.insert(fresh))
        } else {
            out.reserve_exact(self.len);
            wishbone_cuda::Target::Regular(out, self.len)
        }
    }
    pub fn result<'a>(&'a self, out: &'a [T]) -> &'a [T] {
        self.locked.as_deref().unwrap_or(out)
    }
}
