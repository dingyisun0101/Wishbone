//! Zero-background operators in CSR form. Library products use the original
//! orientation. Ordered products use the logical orientation for summation.
use super::*;
use crate::memory::{Allocation, Claim};
use wishbone_cuda::{Csr, Operator, SparseMode};

pub(crate) fn sparse_vector<D: Domain, T: DType>(
    entries: &Allocation<(usize, Scalar<D, T>)>,
    x: &[Scalar<D, T>],
    n: usize,
    transpose: bool,
    vector: Option<wishbone_cuda::InputId>,
) -> Result<Vec<Scalar<D, T>>> {
    let mut y = buffer(n)?;
    let rt = Runtime::current()?;
    let card = rt
        .fleet()?
        .select(crate::policy::selection().unwrap_or(AUTOMATIC))?;
    let component = precision::<T>()?;
    if component.storage_only() {
        return Err(unsupported("no arithmetic kernel for this encoding"));
    }
    let library = T::INFALLIBLE && !rt.bitwise_policy();
    let mode = if transpose && !library {
        SparseMode::OrderedTranspose
    } else if !library {
        SparseMode::Ordered
    } else if transpose {
        SparseMode::Transpose
    } else {
        SparseMode::Direct
    };
    let reorder = transpose && !library;
    let (rows, columns) = if mode == SparseMode::Transpose {
        (x.len(), n)
    } else {
        (n, x.len())
    };
    let nnz = entries.len();
    if rows.max(columns).max(nnz) > i32::MAX as usize {
        return Err(Error::capacity("spmv"));
    }
    let generation = wishbone_cuda::InputId {
        generation: entries.generation(),
        region: [usize::from(reorder), 0, 0, 0],
    };
    let matrix = Operator {
        generation,
        format: Format {
            component,
            complex: D::COUNT == 2,
        },
        rows,
        columns,
        nnz,
    };
    let mut engine = card.lock()?;
    let bytes = if engine.has_operator(&matrix, mode) {
        engine.spmv(matrix, None, mode, x.as_bytes(), (&mut y, n), vector)
    } else {
        drop(engine);
        let total = (rows + 1 + nnz) * size_of::<i32>() + nnz * size_of::<Scalar<D, T>>();
        let _workspace = Claim::workspace::<u8>(total)?;
        let mut offsets = buffer(rows + 1)?;
        offsets.resize(rows + 1, 0i32);
        let mut indices = buffer(nnz)?;
        let mut values = buffer(nnz)?;
        if reorder {
            for &(p, _) in entries.iter() {
                offsets[p % rows + 1] += 1;
            }
        } else {
            for &(p, v) in entries.iter() {
                offsets[p / columns + 1] += 1;
                indices.push((p % columns) as i32);
                values.push(v);
            }
        }
        for i in 0..rows {
            offsets[i + 1] += offsets[i];
        }
        if reorder {
            // Stable counting scatter keeps the original row order within
            // each new row. Restore the offsets without another allocation.
            indices.resize(nnz, 0);
            values.resize(nnz, Scalar::zero());
            for &(p, v) in entries.iter() {
                let cursor = &mut offsets[p % rows];
                indices[*cursor as usize] = (p / rows) as i32;
                values[*cursor as usize] = v;
                *cursor += 1;
            }
            offsets.rotate_right(1);
            offsets[0] = 0;
        }
        let source = Csr {
            offsets: &offsets,
            indices: &indices,
            values: values.as_slice().as_bytes(),
        };
        card.lock()?.spmv(
            matrix,
            Some(source),
            mode,
            x.as_bytes(),
            (&mut y, n),
            vector,
        )
    }
    .map_err(|failure| match failure {
        Failure::Arithmetic { index, .. } => {
            error(failure).at(vec![index / columns + 1, index % columns + 1])
        }
        other => error(other),
    })?;
    if component.short() {
        crate::runtime::used_emulation();
    }
    crate::runtime::used_gpu(card.info, library, bytes, size_of_val(y.as_slice()));
    Ok(y)
}
