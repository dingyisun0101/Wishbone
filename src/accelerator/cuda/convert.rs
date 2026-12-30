//! Typed conversion and pointwise work on compressed owners.
use super::*;
use crate::memory::Allocation;
use wishbone_cuda::Encoding;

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
    if x.is_empty() {
        return Ok(out);
    }
    out.resize(x.len(), Scalar::zero());
    let rt = Runtime::current()?;
    let card = rt
        .fleet()?
        .select(crate::policy::selection().unwrap_or(AUTOMATIC))?;
    card.lock()?
        .convert(
            encoding::<T>(),
            encoding::<U>(),
            x.as_bytes(),
            out.as_mut_slice().as_mut_bytes(),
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
    crate::runtime::used_gpu(
        card.info,
        false,
        size_of_val(x),
        size_of_val(out.as_slice()),
    );
    Ok(out)
}

pub(crate) fn convert_view<D: Domain, T: DType, U: DType, const N: usize>(
    v: &View<'_, D, T, N>,
) -> Result<Tensor<D, U, N>> {
    if N == 0 {
        return Err(crate::index::mismatch(
            "use scalar read for fully fixed selection",
        ));
    }
    let data = convert(&values(v)?).map_err(|e| locate(v, e))?;
    Ok(Tensor {
        axes: v.plan.axes.clone(),
        lineage: v.plan.lineage(),
        storage: Storage::dense(Owner::fresh(), data)?,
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
                Buffer::Sparse(background, Box::new(Allocation::from_vec(exceptions)?))
            }
        }
    };
    Ok(Storage {
        id,
        len,
        buffer: data,
    })
}
