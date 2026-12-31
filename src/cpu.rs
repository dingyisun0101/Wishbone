//! CPU schedule for independent outputs and fixed floating-point blocks.
//! Checked reductions preserve their canonical logical evaluation order.
pub(crate) mod axes;
pub(crate) mod batch;
pub(crate) mod complex;
pub(crate) mod convert;
pub(crate) mod formula;
pub(crate) mod norm;
pub(crate) mod products;
pub(crate) mod reduce_one;
pub(crate) mod reduction;
pub(crate) mod sparse;
pub(crate) mod stream;
pub(crate) mod transpose;
use crate::{DType, Domain, Result, Scalar, dtype::Op, runtime, storage::buffer};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Provisional scheduling cutoffs, independent of the calculation's semantics.
pub(crate) const GRAIN: usize = 4096;
const MIN_WORK: usize = 8 * GRAIN;
pub(crate) fn parallel(n: usize, grain: usize, cost: usize) -> bool {
    n > grain
        && n.saturating_mul(cost) >= MIN_WORK
        && crate::Runtime::current().map_or(1, |rt| rt.cpu_threads()) > 1
}

// One marker per worker, with no allocation for ordinary pool sizes.
// An untimed plan audit needs the actual worker flags even for direct
// execution. It must never enable the adaptive scheduling policy.
fn track_workers() -> bool {
    #[cfg(wishbone_measure)]
    if crate::measurement::active() {
        return true;
    }
    runtime::observing()
}

fn markers<'a>(
    inline: &'a [AtomicU8; 32],
    large: &'a mut Vec<AtomicU8>,
    n: usize,
) -> &'a [AtomicU8] {
    if n > inline.len() {
        large.resize_with(n, AtomicU8::default);
        large
    } else {
        &inline[..n]
    }
}

/// Rayon partitions the destination exclusively. When failure is possible the
/// caller supplies unpublished storage. Return the earliest failing logical block.
pub(crate) fn blocks<T: Send>(
    data: &mut [T],
    grain: usize,
    cost: usize,
    compute: impl Fn(usize, &mut [T]) -> Result<()> + Sync,
) -> Result<()> {
    #[cfg(wishbone_measure)]
    crate::measurement::kernel(|| {
        format!(
            "blocks/{}/{}/{grain}/{cost}/parallel={}",
            std::any::type_name::<T>(),
            data.len(),
            parallel(data.len(), grain, cost)
        )
    });
    if !parallel(data.len(), grain, cost) {
        return compute(0, data);
    }
    let observed = track_workers();
    let compute = &compute;
    let rt = crate::Runtime::current()?;
    let inline = [const { AtomicU8::new(0) }; 32];
    let mut large = Vec::new();
    let n = if observed { rt.cpu_threads() } else { 0 };
    let workers = markers(&inline, &mut large, n);
    let mut submit = || {
        let failure = data
            .par_chunks_mut(grain)
            .enumerate()
            .find_map_first(|(i, chunk)| {
                if !observed {
                    return compute(i * grain, chunk).err();
                }
                let (result, path) = runtime::observe_block(|| compute(i * grain, chunk));
                let index = rayon::current_thread_index().expect("Rayon worker");
                workers[index].fetch_or(
                    1 | (u8::from(path.emulated) << 1) | (u8::from(path.simd) << 2),
                    Relaxed,
                );
                result.err()
            });
        failure.map_or(Ok(()), Err)
    };
    let result = if let Some(pool) = &rt.workers {
        let Some(result) = pool.parallel(submit) else {
            return compute(0, data);
        };
        result
    } else {
        submit()
    };
    if observed {
        let mut active = 0;
        let mut flags = 0;
        for slot in workers {
            let bits = slot.load(Relaxed);
            active += usize::from(bits != 0);
            flags |= bits;
        }
        runtime::parallel_path(active, flags & 2 != 0, flags & 4 != 0);
    }
    result
}

/// Fill an independent numerical result without a per-component runtime call.
/// Keep the serial path allocation-only until the first successful entry.
pub(crate) fn generate<D: Domain, T: DType>(
    n: usize,
    cost: usize,
    entry: impl Fn(usize) -> Result<Scalar<D, T>> + Sync,
) -> Result<Vec<Scalar<D, T>>> {
    let grain = (GRAIN / cost.max(1)).max(1);
    let mut output = buffer(n)?;
    if !parallel(n, grain, cost) {
        for i in 0..n {
            output.push(entry(i)?);
        }
    } else {
        output.resize(n, Scalar::zero());
        blocks(&mut output, grain, cost, |start, chunk| {
            for (j, x) in chunk.iter_mut().enumerate() {
                *x = entry(start + j)?;
            }
            Ok(())
        })?;
    }
    Ok(output)
}

/// Fill fixed-width groups directly in the final allocation. Rayon initializes
/// disjoint destinations through its indexed collector. Flattening the arrays
/// transfers ownership without copying the computed bytes.
pub(crate) fn groups<V: Send, const W: usize>(
    n: usize,
    simd: bool,
    make: impl Fn(usize) -> [V; W] + Sync,
) -> Result<Option<Vec<V>>> {
    groups_with_cost(n, simd, 1, make)
}

pub(crate) fn groups_with_cost<V: Send, const W: usize>(
    n: usize,
    simd: bool,
    cost: usize,
    make: impl Fn(usize) -> [V; W] + Sync,
) -> Result<Option<Vec<V>>> {
    let rt = crate::Runtime::current()?;
    let grain = (GRAIN / cost).max(W);
    let count = n / W;
    let capacity = n.div_ceil(W);
    if count == 0
        || (count != capacity
            && capacity.saturating_mul(size_of::<[V; W]>()) > rt.budget.available())
    {
        return Ok(None);
    }
    let mut out = buffer::<[V; W]>(capacity)?;
    let make = &make;
    if parallel(n, grain, cost) {
        let observed = track_workers();
        let inline = [const { AtomicU8::new(0) }; 32];
        let mut large = Vec::new();
        let n = if observed { rt.cpu_threads() } else { 0 };
        let workers = markers(&inline, &mut large, n);
        let mut submit = || {
            (0..count)
                .into_par_iter()
                .with_min_len(grain / W)
                .map_init(
                    || {
                        if observed {
                            workers[rayon::current_thread_index().expect("Rayon worker")]
                                .store(1, Relaxed);
                        }
                    },
                    |_, i| make(i),
                )
                .collect_into_vec(&mut out);
            Ok(())
        };
        let result = if let Some(pool) = &rt.workers {
            pool.parallel(submit)
        } else {
            Some(submit())
        };
        if let Some(r) = result {
            r?;
            if observed {
                runtime::parallel_path(
                    workers.iter().filter(|w| w.load(Relaxed) != 0).count(),
                    false,
                    simd,
                );
            }
        } else {
            out.extend((0..count).map(make));
        }
    } else {
        out.extend((0..count).map(make));
    }
    if simd {
        runtime::used_simd();
    }
    Ok(Some(out.into_flattened()))
}

fn validate_dense<D: Domain, T: DType>(
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    op: Op,
    locate: &impl Fn(usize, crate::Error) -> crate::Error,
) -> Result<()> {
    if x.is_empty() || !T::NATIVE_FLOAT {
        return Ok(());
    }
    match op {
        Op::Add | Op::Subtract => return Ok(()),
        Op::Divide if y.len() == 1 => {
            return x[0].check_binary(op, &y[0]).map_err(|e| locate(0, e));
        }
        Op::Multiply if D::COUNT == 1 && y.len() == 1 && y[0].finite() && !y[0].is_zero_value() => {
            return Ok(());
        }
        _ => {}
    }
    for (i, a) in x.iter().enumerate() {
        a.check_binary(op, &y[if y.len() == 1 { 0 } else { i }])
            .map_err(|e| locate(i, e))?;
    }
    Ok(())
}

pub(crate) fn dense_output<D: Domain, T: DType>(
    left: &[Scalar<D, T>],
    right: &[Scalar<D, T>],
    op: Op,
    locate: impl Fn(usize, crate::Error) -> crate::Error + Sync,
) -> Result<Vec<Scalar<D, T>>> {
    debug_assert!(right.len() == 1 || left.len() == right.len());
    validate_dense(left, right, op, &locate)?;
    if let Some(mut out) = T::fresh(left, right, op)? {
        for i in out.len()..left.len() {
            out.push(
                left[i]
                    .binary(op, if right.len() == 1 { right[0] } else { right[i] })
                    .map_err(|e| locate(i, e))?,
            );
        }
        return Ok(out);
    }
    let mut out = buffer(left.len())?;
    out.extend_from_slice(left);
    dense_validated(&mut out, right, op, locate, false)?;
    Ok(out)
}

/// The right input is a scalar or a dense slice in matching logical order.
/// Fallible operations identify the exact entry before returning the error.
pub(crate) fn dense<D: Domain, T: DType>(
    owner: &runtime::Owner,
    dst: &mut [Scalar<D, T>],
    rhs: &[Scalar<D, T>],
    op: Op,
    locate: impl Fn(usize, crate::Error) -> crate::Error + Sync,
) -> Result<()> {
    validate_dense(dst, rhs, op, &locate)?;
    if !runtime::observing() || !(32768..=262144).contains(&dst.len()) {
        return dense_validated(dst, rhs, op, locate, false);
    }
    let key = runtime::exploration::Key {
        dtype: T::NAME,
        operation: op.name(),
        components: D::COUNT,
        entries: dst.len(),
        scalar: rhs.len() == 1,
        threads: crate::Runtime::current()?.cpu_threads(),
    };
    runtime::exploration::execute(owner, key, |serial| {
        dense_validated(dst, rhs, op, locate, serial)
    })
}

fn dense_validated<D: Domain, T: DType>(
    dst: &mut [Scalar<D, T>],
    rhs: &[Scalar<D, T>],
    op: Op,
    locate: impl Fn(usize, crate::Error) -> crate::Error + Sync,
    serial: bool,
) -> Result<()> {
    debug_assert!(rhs.len() == 1 || dst.len() == rhs.len());
    if !serial
        && D::COUNT == 1
        && T::NATIVE_FLOAT
        && rhs.len() == 1
        && stream::eligible(dst)
        && matches!(op, Op::Multiply)
    {
        // Every pair has passed validate_dense. Whole packets and the
        // final tail follow the same arithmetic as the ordered path.
        return stream::sweep(dst, true, |_, x| {
            let done = T::vector(x, rhs, op, None);
            for a in &mut x[done..] {
                *a = a.binary(op, rhs[0]).expect("validated real product");
            }
        });
    }
    let grain = if serial { dst.len() } else { GRAIN };
    blocks(dst, grain, 1, |start, x| {
        let y = if rhs.len() == 1 {
            rhs
        } else {
            &rhs[start..start + x.len()]
        };
        let done = T::vector(x, y, op, None);
        if done != 0 {
            runtime::used_simd();
        }
        for (i, a) in x.iter_mut().enumerate().skip(done) {
            *a = a
                .binary(op, if y.len() == 1 { y[0] } else { y[i] })
                .map_err(|e| locate(start + i, e))?;
        }
        Ok(())
    })
}
