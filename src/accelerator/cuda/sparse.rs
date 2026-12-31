//! Zero-background operators in CSR form. Library products use the original
//! orientation. Ordered products use the logical orientation for summation.
use super::*;
use crate::{memory::Claim, storage::Entries};
use wishbone_cuda::{Csr, Operator, SparseMode};

pub(crate) fn sparse_vector<D: Domain, T: DType>(
    entries: &Entries<Scalar<D, T>>,
    x: &[Scalar<D, T>],
    n: usize,
    transpose: bool,
    vector: Option<wishbone_cuda::InputId>,
) -> Result<Storage<D, T>> {
    let rt = Runtime::current()?;
    let card = rt
        .fleet()?
        .select(crate::policy::selection().unwrap_or(AUTOMATIC))?;
    let component = precision::<T>()?;
    if component.storage_only() {
        return Err(unsupported("no arithmetic kernel for this encoding"));
    }
    let library = T::NATIVE_FLOAT && !rt.bitwise_policy();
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
    let mut y = card.download(n)?;
    let mut engine = card.lock()?;
    let bytes = if engine.has_operator(&matrix, mode) {
        engine.spmv(matrix, None, mode, x.as_bytes(), y.destination(n), vector)
    } else {
        drop(engine);
        let cached = entries.prepared(rows, reorder);
        let _workspace;
        let packed;
        let data = if let Some(plan) = &cached {
            &plan.data
        } else {
            let total = entries
                .row_bytes(rows)
                .ok_or_else(|| Error::capacity("spmv"))?;
            _workspace = Claim::workspace::<u8>(total)?;
            packed = entries
                .pack(rows, columns, reorder)
                .ok_or_else(|| Error::capacity("spmv"))?;
            &packed
        };
        let source = Csr {
            offsets: &data.offsets,
            indices: &data.columns,
            values: data.values.as_slice().as_bytes(),
        };
        card.lock()?.spmv(
            matrix,
            Some(source),
            mode,
            x.as_bytes(),
            y.destination(n),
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
    crate::runtime::used_gpu(card.info, library, bytes, size_of_val(&y[..]));
    Ok(Storage::allocated(Owner::fresh(), y))
}
