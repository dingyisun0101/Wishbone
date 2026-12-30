//! Upload a validated real, zero-background operator once. Its original
//! orientation defines the CSR matrix, even when first used as a transpose.
use super::*;
use crate::memory::{Allocation, Claim};
use wishbone_cuda::{Csr, Operator};

pub(crate) fn sparse_vector<D: Domain, T: DType>(
    entries: &Allocation<(usize, Scalar<D, T>)>,
    x: &[Scalar<D, T>],
    y: &mut [Scalar<D, T>],
    transpose: bool,
    vector: Option<wishbone_cuda::InputId>,
) -> Result<()> {
    let rt = Runtime::current()?;
    let card = rt
        .fleet()?
        .select(crate::policy::selection().unwrap_or(AUTOMATIC))?;
    let (rows, columns) = if transpose {
        (x.len(), y.len())
    } else {
        (y.len(), x.len())
    };
    let nnz = entries.len();
    if rows.max(columns).max(nnz) > i32::MAX as usize {
        return Err(Error::capacity("spmv"));
    }
    let component = match T::NAME {
        "F32" => Precision::F32,
        "F64" => Precision::F64,
        _ => return Err(unsupported("sparse component type")),
    };
    let generation = wishbone_cuda::InputId {
        generation: entries.generation(),
        region: [0; 4],
    };
    let matrix = Operator {
        generation,
        component,
        rows,
        columns,
        nnz,
    };
    let mut engine = card.lock()?;
    let bytes = if engine.has_operator(&matrix) {
        engine.spmv(
            matrix,
            None,
            transpose,
            x.as_bytes(),
            y.as_mut_bytes(),
            vector,
        )
    } else {
        drop(engine);
        let total = (rows + 1 + nnz) * size_of::<i32>() + nnz * size_of::<Scalar<D, T>>();
        let _workspace = Claim::workspace::<u8>(total)?;
        let mut offsets = buffer(rows + 1)?;
        offsets.resize(rows + 1, 0i32);
        let mut indices = buffer(nnz)?;
        let mut values = buffer(nnz)?;
        for &(p, v) in entries.iter() {
            offsets[p / columns + 1] += 1;
            indices.push((p % columns) as i32);
            values.push(v);
        }
        for i in 0..rows {
            offsets[i + 1] += offsets[i];
        }
        let source = Csr {
            offsets: &offsets,
            indices: &indices,
            values: values.as_slice().as_bytes(),
        };
        card.lock()?.spmv(
            matrix,
            Some(source),
            transpose,
            x.as_bytes(),
            y.as_mut_bytes(),
            vector,
        )
    }
    .map_err(error)?;
    crate::runtime::used_gpu(card.info, true, bytes, size_of_val(y));
    Ok(())
}
