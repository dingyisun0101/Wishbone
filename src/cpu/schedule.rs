//! CPU worker admission and collection of actual kernel flags.
use crate::{DType, Domain, Result, Scalar, runtime, storage::buffer};
use rayon::prelude::*;
use std::sync::atomic::{AtomicU8, Ordering::Relaxed};

/// Provisional scheduling cutoffs, independent of the calculation's semantics.
pub(crate) const GRAIN: usize = 4096;
const MIN_WORK: usize = 8 * GRAIN;
pub(crate) fn parallel(n: usize, grain: usize, cost: usize) -> bool {
    n > grain
        && n.saturating_mul(cost) >= MIN_WORK
        && crate::Runtime::active().map_or(1, |rt| rt.cpu_threads()) > 1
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

/// One monotonically growing flag set per worker. Repeated blocks usually
/// have the same flags. Read the shared line without taking write ownership
/// unless this block actually adds information. The Rayon join publishes it.
#[inline]
fn publish(slot: &AtomicU8, flags: u8) {
    if slot.load(Relaxed) & flags != flags {
        slot.fetch_or(flags, Relaxed);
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
    let rt = crate::Runtime::active()?;
    let inline = [const { AtomicU8::new(0) }; 32];
    let mut large = Vec::new();
    let n = if observed {
        rt.workers
            .as_ref()
            .map_or_else(|| rt.cpu_threads(), |w| w.capacity())
    } else {
        0
    };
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
                let flags = 1 | (u8::from(path.emulated) << 1) | (u8::from(path.simd) << 2);
                publish(&workers[index], flags);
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
    let rt = crate::Runtime::active()?;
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
        let n = if observed {
            rt.workers
                .as_ref()
                .map_or_else(|| rt.cpu_threads(), |w| w.capacity())
        } else {
            0
        };
        let workers = markers(&inline, &mut large, n);
        let mut submit = || {
            (0..count)
                .into_par_iter()
                .with_min_len(grain / W)
                .map_init(
                    || {
                        if observed {
                            publish(
                                &workers[rayon::current_thread_index().expect("Rayon worker")],
                                1,
                            );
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
