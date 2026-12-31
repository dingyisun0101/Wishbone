//! Uniform contiguous operations with no possible failure after validation.
use super::{GRAIN, blocks};
use crate::workers::STREAM_THREADS;
use crate::{DType, Domain, Result, Runtime, Scalar, dtype::Op, memory::Allocation, runtime};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use zerocopy::{FromBytes, IntoBytes};

// A matching spare is already charged to the runtime and can be reclaimed
// under pressure. Changing schedule at a byte boundary would also discard
// locality and output reuse for two otherwise identical long sweeps.
pub(super) fn eligible<T>(data: &[T]) -> bool {
    data.len() >= GRAIN
}

// Keep a worker's region stable across consecutive sweeps. Slices are split
// before dispatch. The scope joins all workers, including during unwinding.
pub(crate) fn sweep<T: Send>(
    dst: &mut [T],
    simd: bool,
    f: impl Fn(usize, &mut [T]) + Sync,
) -> Result<()> {
    if simd {
        runtime::used_simd();
    }
    tiles(dst, simd, GRAIN, 1, 64, f)
}

/// Schedule indivisible records by work per record. The alignment applies
/// only to stripe boundaries, never to the numerical reduction tree.
pub(super) fn tiles<T: Send>(
    dst: &mut [T],
    simd: bool,
    grain: usize,
    cost: usize,
    alignment: usize,
    f: impl Fn(usize, &mut [T]) + Sync,
) -> Result<()> {
    if compact(
        dst,
        simd,
        cost,
        alignment,
        |_, _| (),
        |_, start, y| f(start, y),
    )? {
        return Ok(());
    }
    blocks(dst, grain, cost, |start, chunk| {
        f(start, chunk);
        Ok(())
    })
}

// Capture the old values shared by two stripes before either can write.
// Each worker then needs just its own mutable slice and two copied values.
pub(super) fn neighbors<T: Copy + Send + Sync>(
    data: &mut [T],
    simd: bool,
    f: impl Fn(T, &mut [T], T) + Sync,
) -> Result<bool> {
    if simd {
        runtime::used_simd();
    }
    let n = data.len();
    let (left, right) = (data[0], data[n - 1]);
    let inner = &mut data[1..n - 1];
    let prepare = |input: &[T], chunk| {
        let mut border = [(left, right); STREAM_THREADS + 1];
        for (i, start) in (chunk..input.len()).step_by(chunk).enumerate() {
            border[i].1 = input[start];
            border[i + 1].0 = input[start - 1];
        }
        (border, chunk)
    };
    let apply =
        |(border, chunk): &([(T, T); STREAM_THREADS + 1], usize), start: usize, part: &mut [T]| {
            let (l, r) = border[start / chunk];
            f(l, part, r);
        };
    if !compact(inner, simd, 1, 64, prepare, apply)? {
        // Global Rayon pools can vary with the caller's install scope.
        let width = Runtime::current()?.cpu_threads().min(STREAM_THREADS + 1);
        let chunk = inner.len().div_ceil(width).next_multiple_of(64);
        let boundaries = prepare(inner, chunk);
        blocks(inner, chunk, 1, |start, part| {
            apply(&boundaries, start, part);
            Ok(())
        })?;
    }
    Ok(true)
}

fn compact<T: Send, B: Sync>(
    dst: &mut [T],
    simd: bool,
    cost: usize,
    alignment: usize,
    prepare: impl Fn(&[T], usize) -> B,
    f: impl Fn(&B, usize, &mut [T]) + Sync,
) -> Result<bool> {
    let len = dst.len();
    if len.saturating_mul(cost) >= 8 * GRAIN
        && let Some(workers) = &Runtime::current()?.workers
        && workers.count() >= 2
    {
        if let Some(active) = workers.team(true, |pool| {
            let width = pool.current_num_threads();
            let total = width + usize::from(workers.count() > width);
            let chunk = len.div_ceil(total).next_multiple_of(alignment);
            #[cfg(wishbone_measure)]
            crate::measurement::kernel(|| {
                format!("sweep/{}/{len}/{total}/{chunk}", std::any::type_name::<T>())
            });
            let state = prepare(dst, chunk);
            let (parallel, local) = dst.split_at_mut((width * chunk).min(len));
            #[repr(align(64))]
            struct Stripe<'a, T>(Mutex<&'a mut [T]>);
            let mut parts: [Stripe<T>; STREAM_THREADS] =
                std::array::from_fn(|_| Stripe(Mutex::new(&mut [] as &mut [T])));
            for (part, out) in parts.iter_mut().zip(parallel.chunks_mut(chunk)) {
                *part.0.get_mut().unwrap() = out;
            }
            let pending = AtomicUsize::new(width);
            pool.in_place_scope(|scope| {
                scope.spawn_broadcast(|_, ctx| {
                    let i = ctx.index();
                    let mut part = parts[i].0.lock().unwrap();
                    if !part.is_empty() {
                        f(&state, i * chunk, &mut part);
                    }
                    pending.fetch_sub(1, Ordering::Release);
                });
                if !local.is_empty() {
                    f(&state, width * chunk, local);
                }
                // Avoid parking the caller just before a short sweep completes.
                // Never depend on spinning for progress.
                for _ in 0..1024 {
                    if pending.load(Ordering::Acquire) == 0 {
                        break;
                    }
                    std::hint::spin_loop();
                }
            });
            len.div_ceil(chunk)
        }) {
            runtime::parallel_path(active, false, simd);
        } else {
            f(&prepare(dst, len), 0, dst);
        }
        return Ok(true);
    }
    Ok(false)
}

pub(crate) fn paired<D: Domain, T: DType>(
    a: &[Scalar<D, T>],
    b: &[Scalar<D, T>],
    op: Op,
) -> Result<Option<Allocation<Scalar<D, T>>>> {
    if !eligible(a)
        || D::COUNT != 1
        || !matches!(op, Op::Add | Op::Subtract)
        || a.len() != b.len()
        || !T::NATIVE_FLOAT
    {
        return Ok(None);
    }
    let mut out = Allocation::reusable(a.len())?;
    macro_rules! apply {
        ($ty:ty,$run:ident) => {{
            use super::formula::{self, Form};
            let a = <[$ty]>::ref_from_bytes(a.as_bytes()).unwrap();
            let b = <[$ty]>::ref_from_bytes(b.as_bytes()).unwrap();
            let dst = <[$ty]>::mut_from_bytes(out.as_mut_bytes()).unwrap();
            formula::$run(
                a,
                b,
                dst,
                if matches!(op, Op::Add) {
                    Form::Sum
                } else {
                    Form::Difference
                },
            )?;
        }};
    }
    match T::NAME {
        "F64" => apply!(f64, double),
        "F32" => apply!(f32, single),
        _ => return Ok(None),
    }
    Ok(Some(out))
}

/// A finite, nonzero real factor cannot introduce an undefined product.
/// Zero and nonfinite factors still require the checked path to locate
/// invalid pairs. The output is completely overwritten before publication.
pub(crate) fn product<D: Domain, T: DType>(
    x: &[Scalar<D, T>],
    k: Scalar<D, T>,
) -> Result<Option<Allocation<Scalar<D, T>>>> {
    if !eligible(x) || D::COUNT != 1 || !T::NATIVE_FLOAT || !k.finite() || k.is_zero_value() {
        return Ok(None);
    }
    let mut out = Allocation::reusable(x.len())?;
    macro_rules! apply {
        ($f:ty,$run:ident) => {{
            use super::formula::{self, Form};
            let a = <[$f]>::ref_from_bytes(x.as_bytes()).unwrap();
            let y = <[$f]>::mut_from_bytes(out.as_mut_bytes()).unwrap();
            let factor = <$f>::read_from_bytes(k.as_bytes()).unwrap();
            formula::$run(a, a, y, Form::ScalarProduct(factor))?;
        }};
    }
    match T::NAME {
        "F64" => apply!(f64, double),
        "F32" => apply!(f32, single),
        _ => return Ok(None),
    }
    Ok(Some(out))
}
