//! Sparse matrix-vector products in both orientations from a single CSR
//! representation. Descriptor and device address lifetimes stay within a call.
use super::*;
use cudarc::cusparse::sys as sp;

#[derive(PartialEq, Eq, Clone)]
pub struct Operator {
    pub generation: crate::InputId,
    pub component: Precision,
    pub rows: usize,
    pub columns: usize,
    pub nnz: usize,
}
pub struct Csr<'a> {
    pub offsets: &'a [i32],
    pub indices: &'a [i32],
    pub values: &'a [u8],
}
impl Operator {
    fn validate(&self, csr: &Csr<'_>) -> Result<()> {
        if csr.offsets.len() != self.rows + 1
            || csr.indices.len() != self.nnz
            || csr.values.len() != self.nnz * self.component.bytes()
            || csr.offsets.first() != Some(&0)
            || csr.offsets.last() != Some(&(self.nnz as i32))
            || csr.offsets.windows(2).any(|p| p[1] < p[0])
            || csr
                .indices
                .iter()
                .any(|&i| i < 0 || i as usize >= self.columns)
        {
            return Err(Failure::Invalid);
        }
        Ok(())
    }
}
fn sparse_status(status: sp::cusparseStatus_t) -> Result<()> {
    if status == sp::cusparseStatus_t::CUSPARSE_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Failure::Driver(format!("cuSPARSE {status:?}")))
    }
}
struct Descriptors {
    a: sp::cusparseSpMatDescr_t,
    x: sp::cusparseDnVecDescr_t,
    y: sp::cusparseDnVecDescr_t,
}
impl Drop for Descriptors {
    fn drop(&mut self) {
        // SAFETY: each descriptor is uniquely owned and any pending work has
        // completed before descriptor destruction.
        unsafe {
            if !self.y.is_null() {
                sp::cusparseDestroyDnVec(self.y);
            }
            if !self.x.is_null() {
                sp::cusparseDestroyDnVec(self.x);
            }
            if !self.a.is_null() {
                sp::cusparseDestroySpMat(self.a);
            }
        }
    }
}
#[derive(Default)]
pub(super) struct Sparse {
    pub(super) handle: sp::cusparseHandle_t,
    pub(super) operator: Option<Operator>,
    vector: Option<(crate::InputId, usize)>,
}
impl Engine {
    pub fn has_operator(&self, matrix: &Operator) -> bool {
        self.sparse.operator.as_ref() == Some(matrix)
    }
    fn sparse_handle(&mut self) -> Result<sp::cusparseHandle_t> {
        // SAFETY: the engine context is bound. Successful handles are
        // destroyed by Engine::drop with the same context bound.
        unsafe {
            if self.sparse.handle.is_null() {
                if !sp::is_culib_present() {
                    return Err(Failure::Unavailable("cuSPARSE unavailable".into()));
                }
                let mut handle = null_mut();
                sparse_status(sp::cusparseCreate(&mut handle))?;
                if let Err(e) = sparse_status(sp::cusparseSetStream(handle, self.stream.cast())) {
                    sp::cusparseDestroy(handle);
                    return Err(e);
                }
                self.sparse.handle = handle;
            }
        }
        Ok(self.sparse.handle)
    }

    /// The first call validates and uploads the entire matrix. Successive
    /// applications to new vectors may refer to the same immutable generation.
    pub fn spmv(
        &mut self,
        matrix: Operator,
        source: Option<Csr<'_>>,
        transpose: bool,
        x: &[u8],
        out: &mut [u8],
        key: Option<crate::InputId>,
    ) -> Result<usize> {
        let (r, c, n) = (matrix.rows, matrix.columns, matrix.nnz);
        if [r, c, n].iter().any(|&v| v == 0 || v > i32::MAX as usize) {
            return Err(Failure::Invalid);
        }
        let ty = match matrix.component {
            Precision::F32 => sp::cudaDataType_t::CUDA_R_32F,
            Precision::F64 => sp::cudaDataType_t::CUDA_R_64F,
            _ => return Err(Failure::Invalid),
        };
        let w = matrix.component.bytes();
        let (nx, ny) = if transpose { (r, c) } else { (c, r) };
        if nx * w != x.len() || ny * w != out.len() {
            return Err(Failure::Invalid);
        }
        if let Some(data) = &source {
            matrix.validate(data)?;
        } else if !self.has_operator(&matrix) {
            return Err(Failure::Invalid);
        }
        let _bound = self.bind()?;
        let handle = self.sparse_handle()?;
        let op = if transpose {
            sp::cusparseOperation_t::CUSPARSE_OPERATION_TRANSPOSE
        } else {
            sp::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE
        };
        let alg = sp::cusparseSpMVAlg_t::CUSPARSE_SPMV_ALG_DEFAULT;
        // Reserve both vector slots at the larger length so either orientation
        // can reuse exactly the same CSR addresses.
        let offsets = 0;
        let indices = align((r + 1) * 4)?;
        let values = indices + align(n * 4)?;
        let vx = values + align(n * w)?;
        let vy = vx + align(r.max(c) * w)?;
        let work = vy + align(r.max(c) * w)?;
        if work > self.capacity {
            return Err(Failure::Capacity);
        }
        let mut bytes = work + (self.capacity - work).min(1 << 20);
        let one = if w == 4 {
            u64::from(1.0f32.to_bits())
        } else {
            1.0f64.to_bits()
        };
        let zero = 0u64;
        let alpha = std::ptr::from_ref(&one).cast();
        let beta = std::ptr::from_ref(&zero).cast();
        loop {
            if source.is_none() && bytes > self.allocated {
                return Err(Failure::Capacity);
            }
            self.reserve(bytes)?;
            let base = self.workspace;
            let addr = |i: usize| base + i as u64;
            let mut d = Descriptors {
                a: null_mut(),
                x: null_mut(),
                y: null_mut(),
            };
            // SAFETY: the matrix descriptor dimensions, indices and value
            // counts were validated above. Every device pointer lies in the
            // live workspace. No move or free occurs until the stream drains.
            unsafe {
                let index = sp::cusparseIndexType_t::CUSPARSE_INDEX_32I;
                sparse_status(sp::cusparseCreateCsr(
                    &mut d.a,
                    r as i64,
                    c as i64,
                    n as i64,
                    addr(offsets) as *mut _,
                    addr(indices) as *mut _,
                    addr(values) as *mut _,
                    index,
                    index,
                    sp::cusparseIndexBase_t::CUSPARSE_INDEX_BASE_ZERO,
                    ty,
                ))?;
                sparse_status(sp::cusparseCreateDnVec(
                    &mut d.x,
                    nx as i64,
                    addr(vx) as *mut _,
                    ty,
                ))?;
                sparse_status(sp::cusparseCreateDnVec(
                    &mut d.y,
                    ny as i64,
                    addr(vy) as *mut _,
                    ty,
                ))?;
                let mut scratch = 0;
                sparse_status(sp::cusparseSpMV_bufferSize(
                    handle,
                    op,
                    alpha,
                    d.a,
                    d.x,
                    beta,
                    d.y,
                    ty,
                    alg,
                    &mut scratch,
                ))?;
                if scratch > self.allocated - work {
                    bytes = work.checked_add(scratch).ok_or(Failure::Capacity)?;
                    continue;
                }
                self.inputs = [None, None];
                self.output = None;
                self.sparse.operator = None;
                let mut pending = Pending(Some(self.stream));
                let vector = key.map(|v| (v, x.len()));
                let send = source.is_some() || vector.is_none() || vector != self.sparse.vector;
                let mut uploaded = if send { x.len() } else { 0 };
                if let Some(data) = &source {
                    for (position, ptr, size) in [
                        (
                            offsets,
                            data.offsets.as_ptr().cast(),
                            size_of_val(data.offsets),
                        ),
                        (
                            indices,
                            data.indices.as_ptr().cast(),
                            size_of_val(data.indices),
                        ),
                        (values, data.values.as_ptr().cast(), data.values.len()),
                    ] {
                        check(dr::cuMemcpyHtoDAsync_v2(
                            addr(position),
                            ptr,
                            size,
                            self.stream,
                        ))?;
                        uploaded += size;
                    }
                }
                if send {
                    check(dr::cuMemcpyHtoDAsync_v2(
                        addr(vx),
                        x.as_ptr().cast(),
                        x.len(),
                        self.stream,
                    ))?;
                }
                sparse_status(sp::cusparseSpMV(
                    handle,
                    op,
                    alpha,
                    d.a,
                    d.x,
                    beta,
                    d.y,
                    ty,
                    alg,
                    if scratch == 0 {
                        null_mut()
                    } else {
                        addr(work) as *mut _
                    },
                ))?;
                check(dr::cuStreamSynchronize(self.stream))?;
                pending.0 = None;
                check(dr::cuMemcpyDtoH_v2(
                    out.as_mut_ptr().cast(),
                    addr(vy),
                    out.len(),
                ))?;
                self.sparse.vector = vector;
                self.sparse.operator = Some(matrix);
                return Ok(uploaded);
            }
        }
    }
}
