//! Uniform contiguous operations with no possible failure after validation.
use super::{GRAIN, blocks};
use crate::workers::STREAM_THREADS;
use crate::{DType, Domain, Result, Runtime, Scalar, dtype::Op, memory::Allocation, runtime};
use std::sync::{
    Mutex,
    atomic::{AtomicUsize, Ordering},
};
use zerocopy::{FromBytes, IntoBytes};

// Pooled output is useful for repeated sweeps. Leave very large,
// one-off results to the ordinary output path.
pub(super) fn eligible<T>(data: &[T]) -> bool {
    data.len() >= GRAIN && std::mem::size_of_val(data) <= MAX_SWEEP_BYTES
}

const MAX_SWEEP_BYTES: usize = 4 << 20;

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
    let len = dst.len();
    if len >= 8 * GRAIN
        && let Some(workers) = &Runtime::current()?.workers
        && workers.count() >= 2
        && std::mem::size_of_val(dst) <= MAX_SWEEP_BYTES
    {
        if let Some(active) = workers.team(true, |pool| {
            let width = pool.current_num_threads();
            let total = width + usize::from(workers.count() > width);
            let chunk = len.div_ceil(total).next_multiple_of(64);
            #[cfg(wishbone_measure)]
            crate::measurement::kernel(|| {
                format!("sweep/{}/{len}/{total}/{chunk}", std::any::type_name::<T>())
            });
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
                        f(i * chunk, &mut part);
                    }
                    pending.fetch_sub(1, Ordering::Release);
                });
                if !local.is_empty() {
                    f(width * chunk, local);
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
            return Ok(());
        }
        f(0, dst);
        return Ok(());
    }
    blocks(dst, GRAIN, 1, |start, chunk| {
        f(start, chunk);
        Ok(())
    })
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
        ($ty:ty,$packet:ty,$n:literal) => {{
            let a = <[$ty]>::ref_from_bytes(a.as_bytes()).unwrap();
            let b = <[$ty]>::ref_from_bytes(b.as_bytes()).unwrap();
            let dst = <[$ty]>::mut_from_bytes(out.as_mut_bytes()).unwrap();
            sweep(dst, true, |start, chunk| {
                let (x, xt) = a[start..start + chunk.len()].as_chunks::<$n>();
                let (y, yt) = b[start..start + chunk.len()].as_chunks::<$n>();
                let (packed, tail) = chunk.as_chunks_mut::<$n>();
                let add = matches!(op, Op::Add);
                for ((d, l), r) in packed.iter_mut().zip(x).zip(y) {
                    let (l, r) = (<$packet>::from(*l), <$packet>::from(*r));
                    *d = if add { l + r } else { l - r }.to_array();
                }
                for ((d, &l), &r) in tail.iter_mut().zip(xt).zip(yt) {
                    *d = if add { l + r } else { l - r };
                }
            })?;
        }};
    }
    match T::NAME {
        "F64" => apply!(f64, wide::f64x4, 4),
        "F32" => apply!(f32, wide::f32x8, 8),
        _ => return Ok(None),
    }
    Ok(Some(out))
}
