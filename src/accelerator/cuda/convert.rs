//! Typed conversion and pointwise work on compressed owners.
use super::*;
use crate::storage::Entries;
use wishbone_cuda::{Encoding, Gather};

fn encoding<T: DType>() -> Encoding {
    match T::FORMAT {
        crate::Format::Signed(n) => Encoding::Signed(n),
        crate::Format::Unsigned(n) => Encoding::Unsigned(n),
        crate::Format::Binary {
            exponent,
            fraction,
            finite_only,
        } => Encoding::Binary {
            exponent,
            fraction,
            finite_only,
        },
    }
}

pub(crate) fn convert<D: Domain, T: DType, U: DType>(
    x: &[Scalar<D, T>],
) -> Result<Vec<Scalar<D, U>>> {
    let mut out = buffer(x.len())?;
    if !x.is_empty() {
        let card = selected()?;
        transfer::<D, T, U>(card, x, (&mut out, x.len()), x.len(), Gather::Linear, None)?;
    }
    Ok(out)
}

fn selected() -> Result<&'static Card> {
    Runtime::current()?
        .fleet()?
        .select(crate::policy::selection().unwrap_or(AUTOMATIC))
}

fn transfer<D: Domain, T: DType, U: DType>(
    card: &Card,
    x: &[Scalar<D, T>],
    output: impl wishbone_cuda::Destination,
    n: usize,
    route: Gather<'_>,
    key: Option<wishbone_cuda::InputId>,
) -> Result<std::sync::Arc<()>> {
    let (upload, result) = card
        .lock()?
        .gather_cached(
            [encoding::<T>(), encoding::<U>()],
            x.as_bytes(),
            output,
            D::COUNT,
            route,
            key,
        )
        .map_err(|e| match e {
            Failure::Arithmetic { index, code: 6 } => Error::new(
                "convert",
                Category::Conversion,
                Reason::OutOfRange,
                format!("{} to {}", T::NAME, U::NAME),
            )
            .at(vec![index / D::COUNT + 1]),
            other => error(other),
        })?;
    crate::runtime::used_gpu(card.info, false, upload, n * size_of::<Scalar<D, U>>());
    Ok(result.generation)
}

fn gather<D: Domain, T: DType, U: DType>(
    x: &[Scalar<D, T>],
    n: usize,
    route: Gather<'_>,
    key: Option<wishbone_cuda::InputId>,
) -> Result<Allocation<Scalar<D, U>>> {
    if n == 0 {
        return Allocation::from_vec(Vec::new());
    }
    let card = selected()?;
    let mut out = card.download(n)?;
    let generation = transfer::<D, T, U>(card, x, out.destination(n), n, route, key)?;
    out.received(generation);
    Ok(out)
}

fn interval<V: Send + 'static>(
    data: &Allocation<V>,
    start: usize,
) -> Option<wishbone_cuda::InputId> {
    Some(wishbone_cuda::InputId {
        generation: data.generation(),
        region: [start, 0, 0, 0],
    })
}

pub(crate) fn convert_storage<D: Domain, T: DType, U: DType>(
    source: &Storage<D, T>,
    id: Owner,
) -> Result<Storage<D, U>> {
    if let Buffer::Dense(data) = &source.buffer {
        let values = gather(data, source.len, Gather::Linear, interval(data, 0))?;
        return Ok(Storage::allocated(id, values));
    }
    map_storage(source, id, convert)
}

/// Preserve logical order on the device. A narrow selection of a large
/// backing store is packed before upload to bound PCIe traffic.
fn arranged<D: Domain, T: DType, U: DType, const N: usize>(
    v: &View<'_, D, T, N>,
) -> Result<Allocation<Scalar<D, U>>> {
    if let Some(x) = v.dense() {
        return gather(x, x.len(), Gather::Linear, key(v));
    }
    let n = length(&v.plan.axes)?;
    if let Buffer::Dense(data) = &v.storage.buffer
        && n > 0
        && data.len() <= n.saturating_mul(4)
        && u32::try_from(data.len()).is_ok()
    {
        if let Some((first, strides)) = v.plan.affine() {
            let mut pairs = [[0u32; 2]; N];
            let mut end = first + 1;
            for (i, axis) in v.plan.axes.iter().enumerate() {
                let step = if axis.len > 1 { strides[i] } else { 0 };
                end += (axis.len - 1) * step;
                pairs[N - 1 - i] = [
                    u32::try_from(axis.len).map_err(|_| Error::capacity("gather"))?,
                    step as u32,
                ];
            }
            return gather(
                &data[first..end],
                n,
                Gather::Strides(&pairs),
                interval(data, first),
            );
        }
        let _scratch = crate::memory::Claim::workspace::<u32>(n)?;
        let mut positions = buffer(n)?;
        positions.extend((0..n).map(|i| v.plan.resolve(i) as u32));
        return gather(data, n, Gather::Positions(&positions), interval(data, 0));
    }
    gather(&values(v)?, n, Gather::Linear, key(v))
}

pub(crate) fn convert_view<D: Domain, T: DType, U: DType, const N: usize>(
    v: &View<'_, D, T, N>,
) -> Result<Tensor<D, U, N>> {
    if N == 0 {
        return Err(crate::index::mismatch(
            "use scalar read for fully fixed selection",
        ));
    }
    let data = arranged(v).map_err(|e| locate(v, e))?;
    Ok(Tensor {
        axes: v.plan.axes.clone(),
        lineage: v.plan.lineage(),
        storage: Storage::allocated(Owner::fresh(), data),
    })
}

/// A uniform value occurs at most once in the kernel, at its first logical
/// occurrence. An unused background cannot cause an arithmetic error.
pub(crate) fn map_storage<D: Domain, T: DType, U: DType>(
    source: &Storage<D, T>,
    id: Owner,
    apply: impl FnOnce(&[Scalar<D, T>]) -> Result<Vec<Scalar<D, U>>>,
) -> Result<Storage<D, U>> {
    let len = source.len;
    let data = match &source.buffer {
        Buffer::Dense(values) => return Storage::dense(id, apply(values)?),
        Buffer::Uniform(bg) => Buffer::Uniform(if len == 0 {
            Scalar::zero()
        } else {
            apply(&[*bg])?[0]
        }),
        Buffer::Sparse(bg, entries) => {
            let gap = if entries.len() == len {
                None
            } else {
                Some(
                    entries
                        .iter()
                        .enumerate()
                        .position(|(p, (i, _))| p != *i)
                        .unwrap_or(entries.len()),
                )
            };
            let mut input = buffer(entries.len() + usize::from(gap.is_some()))?;
            input.extend(entries.iter().map(|(_, x)| *x));
            if let Some(i) = gap {
                input.insert(i, *bg);
            }
            let values = apply(&input).map_err(|mut e| {
                if let [i] = e.coordinate.as_slice() {
                    let i = i - 1;
                    if gap != Some(i) {
                        let slot = i - usize::from(gap.is_some_and(|g| g < i));
                        e.coordinate[0] = entries[slot].0 + 1;
                    }
                }
                e
            })?;
            let background = gap.map_or_else(Scalar::zero, |i| values[i]);
            let mut exceptions = buffer(entries.len())?;
            for (p, (i, _)) in entries.iter().enumerate() {
                let v = values[p + usize::from(gap.is_some_and(|g| g <= p))];
                if !v.same_bits(&background) {
                    exceptions.push((*i, v));
                }
            }
            if exceptions.is_empty() {
                Buffer::Uniform(background)
            } else {
                Buffer::Sparse(background, Box::new(Entries::new(exceptions)?))
            }
        }
    };
    Ok(Storage {
        id,
        len,
        buffer: data,
    })
}
