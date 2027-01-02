//! CUDA driver handles stay behind the process runtime. Each stream is
//! serialized independently, including workspace growth and library calls.
mod convert;
mod placement;
mod queue;
pub(crate) use queue::Lease;
mod sparse;
use super::*;
use crate::{Category, Error, Reason, memory::Allocation, policy::invalid};
pub(crate) use convert::{convert, convert_storage, convert_view, map_storage};
pub(crate) use placement::{prefer, prefer_reduction};
pub(crate) use sparse::sparse_vector;
use std::sync::{Mutex, MutexGuard};
use wishbone_cuda::{Engine, Failure};

fn error(f: Failure) -> Error {
    match f {
        Failure::Capacity => Error::capacity("gpu"),
        Failure::Invalid => invalid("incompatible CUDA request"),
        Failure::Unavailable(msg) => unsupported(&msg),
        Failure::Driver(msg) => Error::new("gpu", Category::Device, Reason::Driver, msg),
        Failure::Product { output, term, code } => error(Failure::Arithmetic {
            index: output,
            code,
        })
        .at(vec![output + 1, term + 1]),
        Failure::Arithmetic { index, code: 4 } => {
            unsupported("unordered components").at(vec![index + 1])
        }
        Failure::Arithmetic { index, code } => Error::new(
            "gpu",
            Category::Arithmetic,
            match code {
                2 => Reason::DivisionByZero,
                3 => Reason::NonIntegral,
                5 => Reason::OutOfRange,
                6 => Reason::UndefinedProduct,
                _ => Reason::Overflow,
            },
            match code {
                2 => "divisor must be nonzero",
                6 => "zero times infinity",
                _ => "device arithmetic failure",
            },
        )
        .at(vec![index + 1]),
    }
}
/// Family operations identify the output member and component. Products
/// additionally carry a contraction term which does not enter that address.
pub(crate) fn result_position(e: Error, members: &[crate::Axis], axes: &[crate::Axis]) -> Error {
    if let [first, ..] = e.coordinate[..] {
        let mut flat = first - 1;
        let mut pos = vec![0; members.len() + axes.len()];
        for (axis, c) in members.iter().chain(axes).rev().zip(pos.iter_mut().rev()) {
            *c = flat % axis.len + 1;
            flat /= axis.len;
        }
        e.at(pos)
    } else {
        e
    }
}

pub(crate) fn devices() -> Result<Vec<Device>> {
    wishbone_cuda::devices().map_err(error).map(|list| {
        list.into_iter()
            .map(|d| Device {
                ordinal: d.ordinal,
                memory: d.memory,
                units: d.units,
                fp32_to_fp64: d.fp32_to_fp64,
            })
            .collect()
    })
}

#[derive(Debug)]
pub(crate) struct Fleet {
    cards: Vec<Card>,
    queue: queue::Queue,
}
struct Card {
    info: Device,
    engine: Mutex<Engine>,
    history: Mutex<placement::History>,
}
impl std::fmt::Debug for Card {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        self.info.fmt(f)
    }
}
impl Card {
    fn lock(&self) -> Result<MutexGuard<'_, Engine>> {
        self.engine.lock().map_err(|_| {
            Error::new(
                "gpu",
                Category::Device,
                Reason::Driver,
                "GPU unavailable after failed dispatch",
            )
        })
    }
}
impl Fleet {
    pub(crate) fn new(limits: Limits, target: Execution) -> Result<Self> {
        let mut visible = devices()?;
        if let Execution::Device(d) = target {
            let index = visible
                .iter()
                .position(|x| *x == d)
                .ok_or_else(|| unsupported("GPU not visible"))?;
            visible.swap(0, index);
        }
        if let Some(n) = limits.gpu {
            if n == 0 {
                return Err(invalid("GPU count must be positive"));
            }
            visible.truncate(n);
        }
        if visible.is_empty() && (target.required() || limits.gpu_requested()) {
            return Err(unsupported("no visible GPU"));
        }
        let mut cards = Vec::new();
        for info in visible {
            let cap = limits
                .vram
                .map_or(Ok(info.memory), |v| v.resolve(info.memory))?;
            let units = limits
                .units
                .map_or(Ok(info.units), |v| v.resolve(info.units))?;
            let engine = Engine::new(info.ordinal, units, cap).map_err(error)?;
            cards.push(Card {
                info,
                engine: Mutex::new(engine),
                history: Default::default(),
            });
        }
        let queue = queue::Queue::new(
            cards
                .iter_mut()
                .map(|card| (card.info, card.engine.get_mut().unwrap().capacity())),
        );
        Ok(Self { cards, queue })
    }
    pub(crate) fn usage(&self) -> Result<Vec<GpuUsage>> {
        self.cards
            .iter()
            .map(|c| {
                let e = c.lock()?;
                Ok(GpuUsage {
                    device: c.info,
                    units: e.units(),
                    capacity: e.capacity(),
                    allocated: e.allocated(),
                })
            })
            .collect()
    }
    fn first_eligible(&self) -> Option<&Card> {
        self.select(AUTOMATIC).ok()
    }
    fn select(&self, target: Execution) -> Result<&Card> {
        let grant = crate::runtime::scope::task();
        let permitted = grant.as_ref().and_then(|rt| rt.grant.as_ref());
        self.cards
            .iter()
            .find(|c| {
                permitted.is_none_or(|g| g.device == Some(c.info))
                    && match target {
                        Execution::Device(d) => c.info == d,
                        Execution::Cpu => false,
                        _ => true,
                    }
            })
            .ok_or_else(|| unsupported("requested device is outside runtime allocation"))
    }
}
impl Runtime {
    pub(crate) fn fleet(&self) -> Result<&'static Fleet> {
        let process = Self::current()?;
        if self.grant.as_ref().is_some_and(|g| g.device.is_none())
            || (self.host.is_some()
                && !self.ceilings.gpu_requested()
                && !self.execution().required())
        {
            return Err(unsupported("no device admitted by host or grant"));
        }
        process
            .gpus
            .get_or_init(|| Fleet::new(process.ceilings, AUTOMATIC))
            .as_ref()
            .map_err(Clone::clone)
    }
    pub(crate) fn gpu_scope(&self, target: Execution) -> Result<crate::policy::Scope> {
        let fleet = self.fleet()?;
        // The common one-device case needs neither a queue lock nor a lease.
        if let Some(device) = self.grant.as_ref().and_then(|g| g.device) {
            if matches!(target, Execution::Device(d) if d!=device) {
                return Err(unsupported("device outside grant"));
            }
            return Ok(crate::policy::Scope::enter(Some(Execution::Device(device))));
        }
        if fleet.cards.len() < 2 {
            fleet.select(target)?;
            return Ok(crate::policy::Scope::enter(Some(target)));
        }
        let (device, lease) = fleet.queue.admit(target, self.bitwise_policy())?;
        Ok(crate::policy::Scope::assigned(device, lease))
    }
    pub(crate) fn check_selection(&self, target: Execution) -> Result<()> {
        if target.required() {
            self.fleet()?.select(target)?;
        }
        Ok(())
    }
}
use crate::AUTOMATIC;

use crate::{
    DType, Domain, Scalar, Storage, Tensor, TensorSource, View, dtype,
    index::length,
    runtime::Owner,
    storage::{Buffer, buffer},
    tensor::Alignment,
    unary::Unary,
};
use std::borrow::Cow;
pub(crate) use wishbone_cuda::Op;
use wishbone_cuda::{Format, Plan, Precision};
use zerocopy::IntoBytes;

/// Device-only requests must resolve before any owned payload is changed.
pub(crate) fn required() -> bool {
    crate::policy::selection().is_some_and(Execution::required)
}

/// A zero operator with finite inputs has exact positive zero sums in
/// every supported component encoding. Only the output needs storage.
pub(crate) fn zero_output<D: Domain, T: DType>(n: usize) -> Result<Storage<D, T>> {
    let (card, _) = request::<D, T>(Op::Copy, [n, 1, 1, 1])?;
    let mut output = card.download(n)?;
    card.lock()?.zero(output.destination(n)).map_err(error)?;
    crate::runtime::used_gpu(card.info, false, 0, size_of_val(&output[..]));
    Ok(Storage::allocated(Owner::fresh(), output))
}

// The calibration panel has 65,539 independent entries and host-visible
// outputs. Avoid opening a device for a small or unconfigured request.
// Keep the choice independent of instantaneous queue load and cache hits.
pub(crate) fn prefer_sampling<T: DType>(n: usize) -> bool {
    if crate::policy::selection() != Some(AUTOMATIC) || !(65536..=i32::MAX as usize).contains(&n) {
        return false;
    }
    let Ok(rt) = Runtime::active() else {
        return false;
    };
    if !rt.ceilings.gpu_requested() {
        return false;
    }
    let Some(card) = rt.fleet().ok().and_then(|f| f.first_eligible()) else {
        return false;
    };
    let Ok(engine) = card.lock() else {
        return false;
    };
    let bytes = n
        .saturating_mul(12 + size_of::<T::Word>())
        .saturating_add(4096);
    engine.units() >= 32 && engine.capacity() >= bytes && Engine::has_compiler()
}

pub(crate) fn sample_output<D: Domain, T: DType>(n: usize) -> Result<Allocation<Scalar<D, T>>> {
    let (card, _) = request::<D, T>(Op::Sample, [n, 1, 1, 1])?;
    card.download(n)
}

pub(crate) fn sample<D: Domain, T: DType>(
    counters: &[[u32; 3]],
    generation: std::sync::Arc<()>,
    key: [u32; 2],
    descriptor: [u64; 3],
    output: &mut Allocation<Scalar<D, T>>,
) -> Result<()> {
    let n = counters.len();
    let (card, plan) = request::<D, T>(Op::Sample, [n, 1, 1, 1])?;
    let [kind, a, b] = descriptor;
    let params = [u64::from(key[0]) | u64::from(key[1]) << 32, kind, a, b];
    let input = wishbone_cuda::InputId {
        generation,
        region: [0; 4],
    };
    let (_, upload, result) = card
        .lock()?
        .run_aligned(
            plan,
            counters.as_bytes(),
            params.as_bytes(),
            output.destination(n),
            [Some(input), None],
            None,
        )
        .map_err(error)?;
    output.received(result.generation);
    crate::runtime::used_gpu(card.info, false, upload, size_of_val(&output[..]));
    Ok(())
}

pub(crate) fn dispatch<D: Domain, T: DType, O: Domain>(
    op: Op,
    dimensions: [usize; 4],
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    n: usize,
) -> Result<Vec<Scalar<O, T>>> {
    cached(op, dimensions, x, y, n, [None, None])
}
/// Keys are meaningful only for canonical slices or a directly packed affine
/// matrix. Explicit correspondence tables can change the order independently.
pub(crate) fn key<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
) -> Option<wishbone_cuda::InputId> {
    let Buffer::Dense(data) = &v.storage.buffer else {
        return None;
    };
    let region = if let Some(span) = v.plan.span() {
        [span.start, 0, 0, 0]
    } else if N == 2 {
        let (origin, strides) = v.plan.affine()?;
        [origin, strides[0], strides[1], v.plan.axes[1].len]
    } else {
        return None;
    };
    Some(wishbone_cuda::InputId {
        generation: data.generation(),
        region,
    })
}
/// A noncanonical contraction of two matrix axes reverses their order.
/// Include both strides and the packed row length so the two layouts can
/// never alias, even when a square matrix supplies both operands.
pub(crate) fn transposed_key<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
) -> Option<wishbone_cuda::InputId> {
    if N != 2 {
        return None;
    }
    let Buffer::Dense(data) = &v.storage.buffer else {
        return None;
    };
    let (origin, strides) = v.plan.affine()?;
    Some(wishbone_cuda::InputId {
        generation: data.generation(),
        region: [origin, strides[1], strides[0], v.plan.axes[0].len],
    })
}
/// A pointwise output is either scattered into an existing view or
/// published as a new immutable generation shared with a device copy.
pub(crate) struct Pointwise<D: Domain, T: DType> {
    pub(crate) values: Allocation<Scalar<D, T>>,
}
impl<D: Domain, T: DType> Pointwise<D, T> {
    pub(crate) fn storage(self, id: Owner) -> Result<Storage<D, T>> {
        Ok(Storage::allocated(id, self.values))
    }
}
impl Card {
    fn download<D: Domain, T: DType>(&self, n: usize) -> Result<Allocation<Scalar<D, T>>> {
        match self.pinned_output(n, false)? {
            Some(data) => Ok(data),
            None => Allocation::from_vec(buffer(n)?),
        }
    }

    fn pinned_output<D: Domain, T: DType>(
        &self,
        n: usize,
        scalar: bool,
    ) -> Result<Option<Allocation<Scalar<D, T>>>> {
        Allocation::try_pinned(self.info.ordinal(), n, scalar, |bytes| {
            let mut engine = self.lock()?;
            let block = if scalar {
                engine.mapped_scalar(bytes)
            } else {
                engine.pinned(bytes)
            };
            match block {
                Ok(block) => Ok(Some(block)),
                Err(Failure::Capacity) => Ok(None),
                Err(e) => Err(error(e)),
            }
        })
    }
}
fn pointwise<D: Domain, T: DType>(
    op: Op,
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    mut keys: [Option<wishbone_cuda::InputId>; 2],
    mut rows: Option<&std::sync::Arc<[usize]>>,
) -> Result<Pointwise<D, T>> {
    if x.is_empty() {
        return Ok(Pointwise {
            values: Allocation::from_vec(Vec::new())?,
        });
    }
    let (card, plan) = request::<D, T>(op, [x.len(), 1, 1, 1])?;
    // A compact host gather is also legal under a tight device ceiling.
    // Release the engine before acquiring host workspace.
    let mut packed;
    let mut right = y;
    if let Some(map) = rows
        && !card.lock()?.fits_alignment(size_of_val(x), map.len())
    {
        let width = x.len() / map.len();
        packed = buffer(x.len())?;
        for &i in map.iter() {
            packed.extend_from_slice(&y[i * width..(i + 1) * width]);
        }
        right = &packed;
        rows = None;
        keys[1] = None;
    }
    let mut out = card.download(x.len())?;
    let (used, upload, key) = card
        .lock()?
        .run_aligned(
            plan,
            x.as_bytes(),
            right.as_bytes(),
            out.destination(x.len()),
            keys,
            rows,
        )
        .map_err(error)?;
    crate::runtime::used_gpu(card.info, used, upload, size_of_val(&out[..]));
    out.received(key.generation);
    Ok(Pointwise { values: out })
}
fn device_function<D: Domain, T: DType>(
    function: crate::value_math::Function,
) -> Result<wishbone_cuda::RealFunction> {
    use crate::value_math::Function::*;
    use wishbone_cuda::RealFunction as F;
    if D::COUNT != 1 || !T::NATIVE_FLOAT {
        return Err(unsupported(
            "device scalar functions require native real components",
        ));
    }
    Ok(match function {
        Root => F::Root,
        Magnitude => F::Abs,
        SquaredMagnitude => F::Square,
        Floor => F::Floor,
        Ceiling => F::Ceil,
        Round => F::Round,
        Exp => F::Exp,
        Log => F::Log,
        Sin => F::Sin,
        Cos => F::Cos,
        NextUp => F::NextUp,
        NextDown => F::NextDown,
        Hypotenuse => F::Hypot,
        Min => F::Min,
        Max => F::Max,
        Power => F::Power,
        Clamp => F::Clamp,
        _ => {
            return Err(unsupported(
                "no exact device kernel for this scalar function",
            ));
        }
    })
}

pub(crate) fn scalar_function<D: Domain, T: DType>(
    f: crate::value_math::Function,
    values: &[Scalar<D, T>],
) -> Result<Scalar<D, T>> {
    use wishbone_cuda::{Formula, Instruction};
    let op = device_function::<D, T>(f)?;
    let (card, plan) = request::<D, T>(Op::Local, [1; 4])?;
    let mut steps = vec![Instruction::Sample(&[])];
    steps.extend(
        values[1..]
            .iter()
            .map(|v| Instruction::Constant(v.as_bytes())),
    );
    steps.push(Instruction::Function(op));
    let mut out = card.download(1)?;
    let (upload, result) = card
        .lock()?
        .run_local(
            plan,
            values[0].as_bytes(),
            out.destination(1),
            None,
            Formula {
                axes: &[],
                steps: &steps,
            },
        )
        .map_err(error)?;
    crate::runtime::used_gpu(card.info, false, upload, size_of_val(&out[..]));
    out.received(result.generation);
    Ok(out[0])
}
// Encode ordinary and prepared calculations from the same domain, offsets,
// axis order and boundary rules. The backend copies any retained bytecode.
fn with_formula<D: Domain, T: DType, const N: usize, R>(
    shape: &[crate::Axis; N],
    p: &crate::local::Program<D, T, N>,
    run: impl FnOnce(wishbone_cuda::Formula<'_>) -> Result<R>,
) -> Result<R> {
    use crate::{Boundary, local::Step};
    use wishbone_cuda::{Border, Formula, Instruction};
    let steps: Vec<_> = p
        .code
        .iter()
        .map(|s| {
            Ok(match s {
                Step::Sample(d) => Instruction::Sample(d),
                Step::Constant(c) => Instruction::Constant(c.as_bytes()),
                Step::Binary(op) => Instruction::Operation(binary_op(*op)),
                Step::Negate => Instruction::Operation(Op::Negate),
                Step::Conjugate => Instruction::Operation(Op::Conjugate),
                Step::Function(f) => Instruction::Function(device_function::<D, T>(*f)?),
            })
        })
        .collect::<Result<_>>()?;
    let axes: [_; N] = std::array::from_fn(|i| {
        let border = match p.boundary[i] {
            Boundary::PRESERVE => Border::Preserve,
            Boundary::PERIODIC => Border::Periodic,
            Boundary::ZERO => Border::Zero,
            Boundary::CLAMP => Border::Clamp,
            Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS => Border::Reflect,
            Boundary::REFLECT_WITH_REPEATED_ENDPOINTS => Border::Repeat,
        };
        (shape[i].len, p.before[i], p.after[i], border)
    });
    run(Formula {
        axes: &axes,
        steps: &steps,
    })
}

#[cfg(feature = "realtime")]
pub(crate) fn prepare_local<D: Domain, T: DType, const N: usize>(
    target: Execution,
    shape: &[crate::Axis; N],
    p: &crate::local::Program<D, T, N>,
    input: &[Scalar<D, T>],
) -> Result<wishbone_cuda::ResidentLocal> {
    if input.is_empty() {
        return Err(unsupported(
            "a prepared GPU tensor must have at least one component",
        ));
    }
    let _scope = crate::policy::Scope::enter(Some(target));
    let (card, plan) = request::<D, T>(Op::Local, [input.len(), 1, 1, 1])?;
    with_formula(shape, p, |formula| {
        card.lock()?
            .prepare_local(plan, input.as_bytes(), formula)
            .map_err(error)
    })
}

pub(crate) fn local<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    p: &crate::local::Program<D, T, N>,
    n: usize,
) -> Result<Allocation<Scalar<D, T>>> {
    let (card, plan) = request::<D, T>(Op::Local, [n, 1, 1, 1])?;
    if n == 0 {
        return Allocation::from_vec(Vec::new());
    }
    let input = values(v)?;
    let mut out = card.download(n)?;
    let (upload, result) = with_formula(&v.plan.axes, p, |formula| {
        card.lock()?
            .run_local(plan, input.as_bytes(), out.destination(n), key(v), formula)
            .map_err(|e| locate(v, error(e)))
    })?;
    crate::runtime::used_gpu(card.info, false, upload, size_of_val(&out[..]));
    out.received(result.generation);
    Ok(out)
}
fn empty_result(op: Op, dimensions: [usize; 4], n: usize) -> bool {
    n == 0
        || (dimensions[1] == 0
            && matches!(
                op,
                Op::Product | Op::SharedMatrix | Op::Inner | Op::InnerLeft | Op::InnerRight
            ))
}

/// Download a complete numerical result and retain its immutable device
/// generation for reuse across operations, including a change of domain.
pub(crate) fn retained<D: Domain, T: DType, O: Domain>(
    op: Op,
    dimensions: [usize; 4],
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    n: usize,
    keys: [Option<wishbone_cuda::InputId>; 2],
) -> Result<Allocation<Scalar<O, T>>> {
    if empty_result(op, dimensions, n) {
        let mut out = buffer(n)?;
        out.resize(n, Scalar::zero());
        return Allocation::from_vec(out);
    }
    let (card, plan) = request::<D, T>(op, dimensions)?;
    let mut out = card.download(n)?;
    let (used, upload, key) = card
        .lock()?
        .run_aligned(
            plan,
            x.as_bytes(),
            y.as_bytes(),
            out.destination(n),
            keys,
            None,
        )
        .map_err(error)?;
    crate::runtime::used_gpu(card.info, used, upload, size_of_val(&out[..]));
    out.received(key.generation);
    Ok(out)
}

/// Compute a host-visible inner product. Reuse only the host allocation
/// and validated input generations, never a previous arithmetic result.
pub(crate) fn dot<D: Domain, T: DType>(
    op: Op,
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    keys: [Option<wishbone_cuda::InputId>; 2],
) -> Result<Scalar<D, T>> {
    if x.is_empty() {
        return Ok(Scalar::zero());
    }
    let (card, plan) = request::<D, T>(op, [1, x.len(), 1, 1])?;
    let (value, (used, upload)) = if plan.library
        && T::NATIVE_FLOAT
        && let Some(mut out) = card.pinned_output(1, true)?
    {
        let usage = card
            .lock()?
            .run_cached(plan, x.as_bytes(), y.as_bytes(), out.destination(1), keys)
            .map_err(error)?;
        (out[0], usage)
    } else {
        // Keep the scalar on the stack if no optional pin fits. In
        // particular, do not require workspace for ordered execution.
        let mut value = Scalar::zero();
        let usage = card
            .lock()?
            .run_cached(plan, x.as_bytes(), y.as_bytes(), value.as_mut_bytes(), keys)
            .map_err(error)?;
        (value, usage)
    };
    crate::runtime::used_gpu(card.info, used, upload, size_of_val(&value));
    Ok(value)
}

pub(crate) fn cached<D: Domain, T: DType, O: Domain>(
    op: Op,
    dimensions: [usize; 4],
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    n: usize,
    keys: [Option<wishbone_cuda::InputId>; 2],
) -> Result<Vec<Scalar<O, T>>> {
    let mut out = buffer(n)?;
    if empty_result(op, dimensions, n) {
        out.resize(n, Scalar::zero());
        return Ok(out);
    }
    let (card, plan) = request::<D, T>(op, dimensions)?;
    let (used, upload) = card
        .lock()?
        .run_cached(plan, x.as_bytes(), y.as_bytes(), (&mut out, n), keys)
        .map_err(error)?;
    crate::runtime::used_gpu(card.info, used, upload, size_of_val(out.as_slice()));
    Ok(out)
}

pub(crate) fn reduction_op(reduction: crate::Reduction) -> Op {
    use crate::Reduction;
    match reduction {
        Reduction::SUM => Op::Sum,
        Reduction::PRODUCT => Op::ReduceProduct,
        Reduction::MINIMUM => Op::Min,
        Reduction::MAXIMUM => Op::Max,
    }
}

/// Reduce the original tensor in canonical order. The regular kernels
/// handle the common layouts without per-term index arithmetic.
pub(crate) fn reduce<D: Domain, T: DType, const N: usize, R: crate::tensor::FreeIndices<D, T>>(
    view: &View<'_, D, T, N>,
    selected: [bool; N],
    reduction: crate::Reduction,
    groups: usize,
    free: Vec<crate::Axis>,
) -> Result<R> {
    use crate::Reduction;
    let input = values(view)?;
    let count = selected.iter().filter(|&&s| s).count();
    let columns = reduction == Reduction::SUM && selected[..count].iter().all(|&s| s);
    let op = if columns {
        Op::ColumnSum
    } else {
        reduction_op(reduction)
    };
    let dims = [groups, input.len() / groups, 1, 1];
    // With one output every free axis is a singleton. Even interleaved
    // reductions then consume the entire input in canonical flat order.
    if groups == 1 {
        return R::assemble(free, cached(op, dims, &input, &[], 1, [key(view), None])?);
    }
    if columns || selected[N - count..].iter().all(|&s| s) {
        let out = retained(op, dims, &input, &[], groups, [key(view), None])?;
        return R::from_storage(free, Storage::allocated(Owner::fresh(), out));
    }
    let axes: [_; N] = std::array::from_fn(|i| (view.plan.axes[i].len, selected[i]));
    let (card, plan) = request::<D, T>(op, dims)?;
    let mut out = card.download(groups)?;
    let (upload, result) = card
        .lock()?
        .reduce_axes(
            plan,
            input.as_bytes(),
            out.destination(groups),
            key(view),
            &axes,
        )
        .map_err(error)?;
    crate::runtime::used_gpu(card.info, false, upload, size_of_val(&out[..]));
    out.received(result.generation);
    R::from_storage(free, Storage::allocated(Owner::fresh(), out))
}

/// Share contiguous host data during transfer. A noncanonical view is packed
/// in mathematical order without changing its backing object.
pub(crate) fn values<'a, D: Domain, T: DType, const N: usize>(
    v: &View<'a, D, T, N>,
) -> Result<Cow<'a, [Scalar<D, T>]>> {
    if let Some(data) = v.dense() {
        return Ok(Cow::Borrowed(data));
    }
    let n = length(&v.plan.axes)?;
    if N == 2
        && n > 0
        && let Some((origin, strides)) = v.plan.affine()
        && let Buffer::Dense(data) = &v.storage.buffer
    {
        let rows = v.plan.axes[0].len;
        let cols = v.plan.axes[1].len;
        let mut packed = buffer(n)?;
        for i in 0..rows {
            let base = origin + i * strides[0];
            if strides[1] == 1 {
                packed.extend_from_slice(&data[base..base + cols]);
            } else {
                packed.extend((0..cols).map(|j| data[base + j * strides[1]]));
            }
        }
        return Ok(Cow::Owned(packed));
    }
    let mut out = buffer(n)?;
    out.extend((0..n).map(|i| v.get(i)));
    Ok(Cow::Owned(out))
}
/// A gathered argument must never reuse the generation of an input in
/// a different logical order. Keep the key next to the actual payload.
pub(crate) struct Operand<'a, D: Domain, T: DType> {
    pub(crate) data: Cow<'a, [Scalar<D, T>]>,
    pub(crate) key: Option<wishbone_cuda::InputId>,
}

pub(crate) fn operand<'a, D: Domain, T: DType, const N: usize>(
    view: &View<'a, D, T, N>,
    direct: bool,
    len: usize,
    offset: impl Fn(usize) -> usize + Sync,
) -> Result<Operand<'a, D, T>> {
    if direct {
        return Ok(Operand {
            data: values(view)?,
            key: key(view),
        });
    }
    let data = crate::cpu::generate(len, 1, |i| Ok(view.get(offset(i))))?;
    Ok(Operand {
        data: Cow::Owned(data),
        key: None,
    })
}

pub(crate) fn binary_op(op: dtype::Op) -> Op {
    match op {
        dtype::Op::Add => Op::Add,
        dtype::Op::Subtract => Op::Subtract,
        dtype::Op::Multiply => Op::Multiply,
        dtype::Op::Divide => Op::Divide,
    }
}
pub(crate) fn binary<D: Domain, T: DType, const N: usize>(
    x: &View<'_, D, T, N>,
    y: &View<'_, D, T, N>,
    align: &Alignment<N>,
    op: dtype::Op,
) -> Result<Pointwise<D, T>> {
    // Neighboring views of a field often overlap almost completely.
    // Borrow their union only when both traverse one canonical allocation
    // in the requested pairing. Never infer aliasing from raw addresses.
    if align.direct
        && let (Buffer::Dense(left), Buffer::Dense(right)) = (&x.storage.buffer, &y.storage.buffer)
        && std::sync::Arc::ptr_eq(left, right)
        && let (Some(a), Some(b)) = (x.plan.span(), y.plan.span())
        && a.len() == b.len()
        && a.start < b.end
        && b.start < a.end
    {
        let lo = a.start.min(b.start);
        let hi = a.end.max(b.end);
        let n = a.len();
        let (card, plan) = request::<D, T>(binary_op(op), [n, 1, 1, 1])?;
        let mut out = card.download(n)?;
        let id = wishbone_cuda::InputId {
            generation: left.generation(),
            region: [lo, 0, 0, 0],
        };
        let (used, upload, key) = card
            .lock()?
            .run_windows(
                plan,
                left[lo..hi].as_bytes(),
                [a.start - lo, b.start - lo],
                out.destination(n),
                id,
                left.copied(lo..hi),
            )
            .map_err(|e| locate(x, error(e)))?;
        crate::runtime::used_gpu(card.info, used, upload, size_of_val(&out[..]));
        out.received(key.generation);
        return Ok(Pointwise { values: out });
    }
    let xdata = values(x)?;
    let n = xdata.len();
    let rows = align.leading_map();
    let natural = align.direct || rows.is_some();
    let ydata = if natural {
        values(y)?
    } else {
        let mut packed = buffer(n)?;
        packed.extend((0..n).map(|i| y.get(align.offset(&x.plan.axes, &y.plan.axes, i))));
        Cow::Owned(packed)
    };
    pointwise(
        binary_op(op),
        &xdata,
        &ydata,
        [key(x), if natural { key(y) } else { None }],
        rows,
    )
    .map_err(|e| locate(x, e))
}

/// Device status reports a flat lane. Restore the public one-based logical
/// position and its address in the backing allocation before returning it.
fn locate<D: Domain, T: DType, const N: usize>(v: &View<'_, D, T, N>, mut e: Error) -> Error {
    if matches!(e.category, Category::Arithmetic | Category::Conversion)
        && let [i] = e.coordinate.as_slice()
    {
        let p = i - 1;
        e.owner_coordinate = v.plan.owner_coordinate(v.plan.resolve(p));
        e.coordinate = crate::index::coords(&v.plan.axes, p).to_vec();
    }
    e
}
pub(crate) fn unary_view<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    op: Unary<D, T>,
) -> Result<Pointwise<D, T>> {
    let x = values(v)?;
    let keys = [key(v), None];
    match op {
        Unary::Scale(f) => pointwise(Op::Multiply, &x, &[f], keys, None),
        Unary::Divide(f) => pointwise(Op::Divide, &x, &[f], keys, None),
        Unary::Negate => pointwise(Op::Negate, &x, &[], keys, None),
        Unary::Conjugate => pointwise(Op::Conjugate, &x, &[], keys, None),
    }
    .map_err(|e| locate(v, e))
}
pub(crate) fn unary<D: Domain, T: DType>(
    x: &[Scalar<D, T>],
    op: Unary<D, T>,
) -> Result<Vec<Scalar<D, T>>> {
    let args = [x.len(), 1, 1, 1];
    match op {
        Unary::Scale(f) => dispatch(Op::Multiply, args, x, &[f], x.len()),
        Unary::Divide(f) => dispatch(Op::Divide, args, x, &[f], x.len()),
        Unary::Negate => dispatch(Op::Negate, args, x, &[], x.len()),
        Unary::Conjugate => dispatch(Op::Conjugate, args, x, &[], x.len()),
    }
}
pub(crate) fn publish<D: Domain, T: DType, const N: usize>(
    x: &View<'_, D, T, N>,
    id: Owner,
    entries: Pointwise<D, T>,
) -> Result<Tensor<D, T, N>> {
    Ok(Tensor {
        axes: x.plan.axes.clone(),
        lineage: x.plan.lineage(),
        storage: entries.storage(id)?,
    })
}
pub(crate) fn paired<D: Domain, T: DType, const N: usize>(
    t: &Tensor<D, T, N>,
    id: Owner,
    other: &View<'_, D, T, N>,
    map: &Alignment<N>,
    op: dtype::Op,
) -> Result<Tensor<D, T, N>> {
    let view = t.as_view();
    let data = binary(&view, other, map, op)?;
    Ok(Tensor {
        axes: t.axes.clone(),
        lineage: t.lineage.clone(),
        storage: data.storage(id)?,
    })
}

pub(crate) fn inner(convention: crate::InnerProduct) -> Op {
    match convention {
        crate::InnerProduct::LEFT => Op::InnerLeft,
        crate::InnerProduct::RIGHT => Op::InnerRight,
        _ => Op::Inner,
    }
}
pub(crate) fn outer(conjugation: crate::Conjugation) -> Op {
    match conjugation {
        crate::Conjugation::LEFT => Op::OuterLeft,
        crate::Conjugation::RIGHT => Op::OuterRight,
        _ => Op::Outer,
    }
}
pub(crate) fn transpose<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    mode: crate::Transpose,
) -> Result<Allocation<Scalar<D, T>>> {
    let a = &v.plan.axes;
    let op = if mode == crate::Transpose::CONJUGATE {
        Op::Adjoint
    } else {
        Op::Transpose
    };
    retained(
        op,
        [a[N - 2].len, a[N - 1].len, 1, length(&a[..N - 2])?],
        &values(v)?,
        &[],
        length(a)?,
        [key(v), None],
    )
}

fn precision<T: DType>() -> Result<Precision> {
    Ok(match T::FORMAT {
        crate::Format::Signed(bits) => Precision::Integer { bits, signed: true },
        crate::Format::Unsigned(bits) => Precision::Integer {
            bits,
            signed: false,
        },
        _ if T::NAME == "F8E4M3FN" => Precision::F8E4M3FN,
        _ if T::NAME == "F128" => Precision::F128,
        _ if T::NAME == "F8E5M2" => Precision::F8E5M2,
        _ if T::NAME == "F16" => Precision::F16,
        _ if T::NAME == "BF16" => Precision::BF16,
        _ if T::NAME == "F32" => Precision::F32,
        _ if T::NAME == "F64" => Precision::F64,
        _ => {
            return Err(unsupported(
                "no CUDA kernel for the requested component type",
            ));
        }
    })
}
// Compare kernels after choosing the device. Only ordinary products
// use these shape rules. A bitwise product always uses
// the fixed arithmetic order, independent of the partition size.
fn ordered_product(
    Format { component, complex }: Format,
    [m, k, n, batches]: [usize; 4],
    fp32_to_fp64: u32,
) -> bool {
    if batches != 1 {
        // Tiny matrix pairs cannot amortize a general batched GEMM.
        // The F64 device rate also matters on consumer hardware.
        if batches == 0 || m < 2 || n == 0 || !matches!(component, Precision::F32 | Precision::F64)
        {
            return false;
        }
        if n == 1 {
            // With a separate vector for each member, short rows are
            // cheaper in one ordered kernel than a series of small GEMMs.
            // For moderate real F64 rows, a single ordered pass can
            // populate the device and mapped host outputs together.
            // Smaller results do not qualify for pooled pinned storage.
            if component == Precision::F64
                && !complex
                && (16..=64).contains(&k)
                && m.saturating_mul(batches) >= 8192
            {
                return true;
            }
            let short = component == Precision::F32 && !complex;
            return k <= if short { 24 } else { 12 };
        }
        let largest = m.max(n);
        let outputs = m.saturating_mul(n).saturating_mul(batches);
        return (largest <= 32 && k <= 24)
            || (outputs <= 32768 && k <= 128 && largest <= 256)
            || (component == Precision::F32
                && !complex
                && m.min(n) <= 32
                && largest <= 64
                && k <= 160)
            || (component == Precision::F64 && fp32_to_fp64 >= 64 && largest <= 256 && k <= 512)
            || (component == Precision::F32
                && m.min(n) >= 32
                && k >= 32
                && if complex {
                    largest <= 112 && k <= 112
                } else {
                    largest <= 64 && k <= 64
                });
    }
    if complex {
        // A complex term updates two accumulators. Single precision
        // benefits from cuBLAS tiling earlier than double precision.
        if !matches!(component, Precision::F32 | Precision::F64) || m < 2 || n < 2 {
            return false;
        }
        // The number of independent accumulators matters more than
        // the longest side. Long dots with few outputs favor cuBLAS.
        let outputs = m.saturating_mul(n);
        return (outputs < 16384 && k <= 160)
            || (component == Precision::F64
                && fp32_to_fp64 >= 64
                && m.min(n) >= 16
                && (k <= 384 || (k <= 4096 && outputs > 16384)));
    }
    // A modest real product can finish sooner in a single launch.
    // Larger F64 products benefit on devices with low relative F64
    // throughput. Leave long inner dimensions to the library.
    if matches!(component, Precision::F32 | Precision::F64)
        && (2..=64).contains(&m)
        && (2..=64).contains(&n)
        && k <= 64
    {
        return true;
    }
    if component == Precision::F64 && fp32_to_fp64 >= 64 && m >= 64 && n >= 64 && k <= 1024 {
        return true;
    }
    if m < 1024 || !(1..=8).contains(&n) {
        return false;
    }
    match component {
        Precision::F32 => k <= 12,
        Precision::F64 if n > 1 => k <= 128,
        Precision::F64 if m >= 16384 => k <= 64,
        Precision::F64 if m >= 4096 => k <= 32,
        Precision::F64 => k <= 12,
        _ => false,
    }
}
fn request<D: Domain, T: DType>(op: Op, dimensions: [usize; 4]) -> Result<(&'static Card, Plan)> {
    let component = precision::<T>()?;
    if !component.supports(op) {
        return Err(unsupported("no arithmetic kernel for this encoding"));
    }
    if component.emulates(op) {
        crate::runtime::used_emulation();
    }
    let rt = Runtime::active()?;
    let card = rt
        .fleet()?
        .select(crate::policy::selection().unwrap_or(AUTOMATIC))?;
    let [rows, inner, cols, batches] = dimensions;
    let format = Format {
        component,
        complex: D::COUNT == 2,
    };
    let plan = Plan {
        format,
        op,
        rows,
        inner,
        cols,
        batches,
        // This adapter also benchmarks cuBLAS nrm2 directly. Wishbone
        // requires subnormal lengths and hypot's infinity precedence.
        library: op != Op::Norm
            && !rt.bitwise_policy()
            && !(op == Op::Product && ordered_product(format, dimensions, card.info.fp32_to_fp64)),
    };
    Ok((card, plan))
}

/// Check residency before paying to gather a strided or permuted matrix.
pub(crate) fn resident<D: Domain, T: DType>(
    op: Op,
    dimensions: [usize; 4],
    entries: [usize; 2],
    n: usize,
    keys: [Option<wishbone_cuda::InputId>; 2],
) -> Result<Option<Storage<D, T>>> {
    let (card, plan) = request::<D, T>(op, dimensions)?;
    let [x, y] = entries.map(|n| {
        n.checked_mul(size_of::<Scalar<D, T>>())
            .ok_or_else(|| Error::capacity("gpu"))
    });
    let mut out = card.download(n)?;
    let Some((used, key)) = card
        .lock()?
        .resident_result(plan, [x?, y?], out.destination(n), keys)
        .map_err(error)?
    else {
        return Ok(None);
    };
    crate::runtime::used_gpu(card.info, used, 0, size_of_val(&out[..]));
    out.received(key.generation);
    Ok(Some(Storage::allocated(Owner::fresh(), out)))
}
