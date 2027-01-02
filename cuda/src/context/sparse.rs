//! Sparse matrix-vector products share the CSR upload and device storage.
//! Library calls can reuse both orientations. Ordered calls require the CSR
//! entries in logical summation order, including for the transpose.
use super::*;
use cudarc::cusparse::sys as sp;

#[derive(PartialEq, Eq, Clone)]
pub struct Operator {
    pub generation: crate::InputId,
    pub format: Format,
    pub rows: usize,
    pub columns: usize,
    pub nnz: usize,
}
#[derive(Clone, Copy, PartialEq, Eq)]
pub enum SparseMode {
    Direct,
    Transpose,
    Ordered,
    /// The caller supplied the transposed CSR in logical summation order.
    OrderedTranspose,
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
            || csr.values.len() != self.nnz * self.format.width()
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
    pub(super) operators: [Option<Operator>; 2],
    ordered: bool,
    paired: bool,
    vector: Option<(crate::InputId, usize)>,
}
impl Engine {
    pub fn has_operator(&self, matrix: &Operator, mode: SparseMode) -> bool {
        let ordered = matches!(mode, SparseMode::Ordered | SparseMode::OrderedTranspose);
        let slot = usize::from(mode == SparseMode::OrderedTranspose);
        self.sparse.ordered == ordered && self.sparse.operators[slot].as_ref() == Some(matrix)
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
        mode: SparseMode,
        x: &[u8],
        mut out: impl Destination,
        key: Option<crate::InputId>,
    ) -> Result<usize> {
        let (r, c, n) = (matrix.rows, matrix.columns, matrix.nnz);
        if [r, c, n].iter().any(|&v| v == 0 || v > i32::MAX as usize) {
            return Err(Failure::Invalid);
        }
        let fmt = matrix.format;
        if fmt.component.storage_only() {
            return Err(Failure::Invalid);
        }
        if let Precision::Integer { bits, .. } = fmt.component
            && !matches!(bits, 8 | 16 | 32 | 64 | 128)
        {
            return Err(Failure::Invalid);
        }
        use sp::cudaDataType_t::*;
        let ty = match (fmt.component, fmt.complex) {
            _ if matches!(mode, SparseMode::Ordered | SparseMode::OrderedTranspose) => None,
            (Precision::F32, false) => Some(CUDA_R_32F),
            (Precision::F64, false) => Some(CUDA_R_64F),
            (Precision::F32, true) => Some(CUDA_C_32F),
            (Precision::F64, true) => Some(CUDA_C_64F),
            _ => return Err(Failure::Invalid),
        };
        let w = fmt.width();
        let transpose = mode == SparseMode::Transpose;
        let (nx, ny) = if transpose { (r, c) } else { (c, r) };
        if nx * w != x.len() || ny * w != out.byte_len()? {
            return Err(Failure::Invalid);
        }
        if let Some(data) = &source {
            matrix.validate(data)?;
        } else if !self.has_operator(&matrix, mode) {
            return Err(Failure::Invalid);
        }
        let context = self.context.clone();
        let _bound = context.bind()?;
        let library = ty
            .map(|ty| self.sparse_handle().map(|h| (ty, h)))
            .transpose()?;
        let mut ordered = null_mut();
        if library.is_none() {
            self.kernel(Some(fmt))?;
            let module = self.modules.get(&Some(fmt)).ok_or(Failure::Invalid)?.0;
            // SAFETY: the loaded module stays live throughout this engine.
            unsafe {
                check(dr::cuModuleGetFunction(
                    &mut ordered,
                    module,
                    c"ordered_csr".as_ptr(),
                ))?;
            }
        }
        let op = if transpose {
            sp::cusparseOperation_t::CUSPARSE_OPERATION_TRANSPOSE
        } else {
            sp::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE
        };
        let alg = sp::cusparseSpMVAlg_t::CUSPARSE_SPMV_ALG_DEFAULT;
        // Reserve both vector slots at the larger length so either orientation
        // can reuse exactly the same CSR addresses.
        let reversed = mode == SparseMode::OrderedTranspose;
        let slot = usize::from(reversed);
        let csr = |rows: usize| -> Result<usize> {
            Ok(align((rows + 1) * 4)? + align(n * 4)? + align(n * w)?)
        };
        let vector_size = align(r.max(c) * w)?;
        // The opposite orientation can share the vector slot exactly
        // when both address the same allocation with exchanged axes.
        let opposite = self.sparse.operators[1 - slot]
            .as_ref()
            .is_some_and(|other| {
                std::sync::Arc::ptr_eq(&other.generation.generation, &matrix.generation.generation)
                    && other.format == matrix.format
                    && other.nnz == n
                    && other.rows == c
                    && other.columns == r
            });
        // Keep fixed addresses for two ordered operators when the extra
        // reservation is small or both have already been requested. Pack
        // the second orientation only on demand. A failed optional growth
        // still allows the compact single-orientation plan.
        let pair_bytes = csr(r)? + csr(c)? + 2 * vector_size + 8;
        let paired = if library.is_some() {
            false
        } else if self.has_operator(&matrix, mode) {
            self.sparse.paired
        } else if pair_bytes <= self.allocated {
            true
        } else if pair_bytes <= self.workspace_limit() && (opposite || csr(c)? <= 64 << 20) {
            match self.reserve(pair_bytes) {
                Ok(()) => true,
                Err(Failure::Capacity) => false,
                Err(e) => return Err(e),
            }
        } else {
            false
        };
        let offsets = if paired && reversed { csr(c)? } else { 0 };
        let indices = offsets + align((r + 1) * 4)?;
        let values = indices + align(n * 4)?;
        let vx = csr(r)? + if paired { csr(c)? } else { 0 };
        let vy = vx + vector_size;
        let work = vy + vector_size;
        if work > self.workspace_limit() {
            return Err(Failure::Capacity);
        }
        let mut bytes = work
            .checked_add(if library.is_some() { 0 } else { 8 })
            .ok_or(Failure::Capacity)?;
        let one = [
            if fmt.component.bytes() == 4 {
                u64::from(1.0f32.to_bits())
            } else {
                1.0f64.to_bits()
            },
            0u64,
        ];
        let zero = [0u64; 2];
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
                let mut scratch = 0usize;
                if let Some((ty, handle)) = library {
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
                    if source.is_some() {
                        // Query both orientations before publishing a reusable
                        // operator. Reallocation would otherwise discard its CSR.
                        let mut other = 0usize;
                        let reverse = if transpose {
                            sp::cusparseOperation_t::CUSPARSE_OPERATION_NON_TRANSPOSE
                        } else {
                            sp::cusparseOperation_t::CUSPARSE_OPERATION_TRANSPOSE
                        };
                        sparse_status(sp::cusparseSpMV_bufferSize(
                            handle, reverse, alpha, d.a, d.y, beta, d.x, ty, alg, &mut other,
                        ))?;
                        if other <= self.workspace_limit() - work {
                            scratch = scratch.max(other);
                        }
                    }
                    if scratch > self.allocated - work {
                        bytes = work.checked_add(scratch).ok_or(Failure::Capacity)?;
                        continue;
                    }
                }
                self.dense = Default::default();
                let mut stored = std::mem::take(&mut self.sparse.operators);
                // Growth discards the previous operators. Require a live
                // complementary slot before reusing its vector bytes.
                let shared = paired && self.sparse.paired && opposite && stored[1 - slot].is_some();
                if !shared {
                    stored[1 - slot] = None;
                }
                let mut pending = Pending(Some(self.stream));
                let vector = key.map(|v| (v, x.len()));
                let send = (source.is_some() && !shared)
                    || vector.is_none()
                    || vector != self.sparse.vector;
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
                if let Some((ty, handle)) = library {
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
                } else {
                    let (row, col, val, input, result, flag) = (
                        addr(offsets),
                        addr(indices),
                        addr(values),
                        addr(vx),
                        addr(vy),
                        addr(work),
                    );
                    let (rows, columns) = (r as u32, c as u32);
                    check(dr::cuMemsetD8Async(flag, 255, 8, self.stream))?;
                    macro_rules! arg {
                        ($v:ident) => {
                            std::ptr::from_ref(&$v).cast_mut().cast()
                        };
                    }
                    let mut args = [
                        arg!(row),
                        arg!(col),
                        arg!(val),
                        arg!(input),
                        arg!(result),
                        arg!(flag),
                        arg!(rows),
                        arg!(columns),
                    ];
                    check(dr::cuLaunchKernel(
                        ordered,
                        rows.div_ceil(256),
                        1,
                        1,
                        256,
                        1,
                        1,
                        0,
                        self.stream,
                        args.as_mut_ptr(),
                        null_mut(),
                    ))?;
                }
                check(dr::cuStreamSynchronize(self.stream))?;
                pending.0 = None;
                if library.is_none() && matches!(fmt.component, Precision::Integer { .. }) {
                    let mut failure = u64::MAX;
                    check(dr::cuMemcpyDtoH_v2(
                        std::ptr::from_mut(&mut failure).cast(),
                        addr(work),
                        8,
                    ))?;
                    if failure != u64::MAX {
                        return Err(Failure::Arithmetic {
                            index: (failure >> 2) as usize,
                            code: (failure & 3) as u32,
                        });
                    }
                }
                // A synchronized vector slot contains at least ny * w bytes.
                out.receive(addr(vy))?;
                self.sparse.vector = vector;
                stored[slot] = Some(matrix);
                self.sparse.operators = stored;
                self.sparse.ordered = library.is_none();
                self.sparse.paired = paired;
                return Ok(uploaded);
            }
        }
    }
}
