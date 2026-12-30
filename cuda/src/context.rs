//! Context, streams and a reusable, quota-bound allocation.
//! Each engine is accessed with exclusive ownership. Restore the caller's CUDA
//! context on all exits, including failures during initialization.
use crate::{Failure, Format, Op, Plan, Precision, Result, plan::Axes};
use cudarc::{cublas::sys as blas, driver::sys as dr};
use std::ptr::null_mut;

#[derive(Clone, Copy, Debug)]
pub struct Device {
    pub ordinal: usize,
    pub memory: usize,
    pub units: usize,
}
fn check(code: dr::CUresult) -> Result<()> {
    use dr::CUresult::*;
    match code {
        CUDA_SUCCESS => Ok(()),
        CUDA_ERROR_OUT_OF_MEMORY => Err(Failure::Capacity),
        _ => Err(Failure::Driver(format!("CUDA {code:?}"))),
    }
}
pub fn devices() -> Result<Vec<Device>> {
    // SAFETY: discovery only requests matching library symbols and writes
    // driver scalars into initialized, correctly typed local storage.
    unsafe {
        if !dr::is_culib_present() {
            return Ok(Vec::new());
        }
        let init = dr::cuInit(0);
        if init == dr::CUresult::CUDA_ERROR_NO_DEVICE {
            return Ok(Vec::new());
        }
        check(init)?;
        let mut count = 0;
        check(dr::cuDeviceGetCount(&mut count))?;
        (0..count)
            .map(|ordinal| {
                let (mut d, mut memory, mut units) = (0, 0, 0);
                check(dr::cuDeviceGet(&mut d, ordinal))?;
                check(dr::cuDeviceTotalMem_v2(&mut memory, d))?;
                check(dr::cuDeviceGetAttribute(
                    &mut units,
                    dr::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_MULTIPROCESSOR_COUNT,
                    d,
                ))?;
                Ok(Device {
                    ordinal: ordinal as usize,
                    memory,
                    units: units as usize,
                })
            })
            .collect()
    }
}
struct Pending(Option<dr::CUstream>);
impl Drop for Pending {
    fn drop(&mut self) {
        if let Some(stream) = self.0 {
            // SAFETY: the enclosing engine and its context binding are live.
            unsafe {
                dr::cuStreamSynchronize(stream);
            }
        }
    }
}
struct Binding;
impl Drop for Binding {
    fn drop(&mut self) {
        // SAFETY: every Binding follows exactly one successful push.
        let mut ctx = null_mut();
        unsafe {
            dr::cuCtxPopCurrent_v2(&mut ctx);
        }
    }
}
mod conversion;
mod sparse;
pub use conversion::{Encoding, Gather};
pub use sparse::{Csr, Operator, SparseMode};
pub struct Engine {
    modules: std::collections::HashMap<Option<Format>, (dr::CUmodule, dr::CUfunction)>,
    device: dr::CUdevice,
    context: dr::CUcontext,
    green: dr::CUgreenCtx,
    stream: dr::CUstream,
    blas: blas::cublasHandle_t,
    sparse: sparse::Sparse,
    workspace: dr::CUdeviceptr,
    inputs: [Option<(crate::InputId, usize, usize)>; 2],
    // Last host-visible output, disjoint from both input regions.
    output: Option<(crate::InputId, usize, usize)>,
    allocated: usize,
    capacity: usize,
    units: usize,
}
// SAFETY: the context is never left current across calls. All submissions,
// allocations and handle changes require exclusive access to this engine.
unsafe impl Send for Engine {}

impl Engine {
    pub fn new(ordinal: usize, limit: usize, capacity: usize) -> Result<Self> {
        let info = devices()?
            .get(ordinal)
            .copied()
            .ok_or_else(|| Failure::Unavailable("GPU not visible".into()))?;
        if limit == 0 || limit > info.units || capacity == 0 || capacity > info.memory {
            return Err(Failure::Invalid);
        }
        let mut e = Self {
            modules: Default::default(),
            device: 0,
            context: null_mut(),
            green: null_mut(),
            stream: null_mut(),
            blas: null_mut(),
            sparse: Default::default(),
            workspace: 0,
            inputs: [None, None],
            output: None,
            allocated: 0,
            capacity,
            units: info.units,
        };
        // SAFETY: use handles returned by the same driver and the matching
        // resource tag. The partial engine owns each successfully created handle.
        unsafe {
            check(dr::cuDeviceGet(&mut e.device, ordinal as i32))?;
            if limit == info.units {
                check(dr::cuDevicePrimaryCtxRetain(&mut e.context, e.device))?;
            } else {
                let mut version = 0;
                check(dr::cuDriverGetVersion(&mut version))?;
                if version < 12060 {
                    return Err(Failure::Unavailable(
                        "CUDA 12.6 or later required for SM limits".into(),
                    ));
                }
                let mut input: dr::CUdevResource = std::mem::zeroed();
                check(dr::cuDeviceGetDevResource(
                    e.device,
                    &mut input,
                    dr::CUdevResourceType::CU_DEV_RESOURCE_TYPE_SM,
                ))?;
                let mut group: dr::CUdevResource = std::mem::zeroed();
                // NVIDIA can round the requested minimum up. Never accept a
                // returned partition exceeding the user's maximum.
                let mut n = limit;
                loop {
                    let mut groups = 1;
                    let status = dr::cuDevSmResourceSplitByCount(
                        &mut group,
                        &mut groups,
                        &input,
                        null_mut(),
                        0,
                        n as u32,
                    );
                    if status == dr::CUresult::CUDA_SUCCESS && groups == 1 {
                        let actual = group.__bindgen_anon_1.sm.smCount as usize;
                        if actual > 0 && actual <= limit {
                            e.units = actual;
                            break;
                        }
                    }
                    if n == 1 {
                        return Err(Failure::Unavailable(
                            "no SM partition fits the ceiling".into(),
                        ));
                    }
                    n -= 1;
                }
                let mut desc = null_mut();
                check(dr::cuDevResourceGenerateDesc(&mut desc, &mut group, 1))?;
                check(dr::cuGreenCtxCreate(&mut e.green, desc, e.device, 1))?;
                check(dr::cuCtxFromGreenCtx(&mut e.context, e.green))?;
            }
            let _bound = e.bind()?;
            if e.green.is_null() {
                check(dr::cuStreamCreate(&mut e.stream, 1))?;
            } else {
                check(dr::cuGreenCtxStreamCreate(&mut e.stream, e.green, 1, 0))?;
            }
        }
        Ok(e)
    }
    fn bind(&self) -> Result<Binding> {
        // SAFETY: caller owns the context until the matching pop.
        unsafe {
            check(dr::cuCtxPushCurrent_v2(self.context))?;
        }
        Ok(Binding)
    }
    pub fn units(&self) -> usize {
        self.units
    }
    pub fn allocated(&self) -> usize {
        self.allocated
    }
    pub fn capacity(&self) -> usize {
        self.capacity
    }
}
impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the engine owns each live resource exactly once and has no
        // outstanding host borrows. Release child handles before the context.
        unsafe {
            if !self.context.is_null()
                && let Ok(_binding) = self.bind()
            {
                if !self.stream.is_null() {
                    dr::cuStreamSynchronize(self.stream);
                }
                if !self.sparse.handle.is_null() {
                    cudarc::cusparse::sys::cusparseDestroy(self.sparse.handle);
                }
                if !self.blas.is_null() {
                    blas::cublasDestroy_v2(self.blas);
                }
                for (_, (module, _)) in self.modules.drain() {
                    dr::cuModuleUnload(module);
                }
                if self.workspace != 0 {
                    dr::cuMemFree_v2(self.workspace);
                }
                if !self.stream.is_null() {
                    dr::cuStreamDestroy_v2(self.stream);
                }
            }
            if !self.green.is_null() {
                dr::cuGreenCtxDestroy(self.green);
            } else if !self.context.is_null() {
                dr::cuDevicePrimaryCtxRelease_v2(self.device);
            }
        }
    }
}

fn library(code: blas::cublasStatus_t) -> Result<()> {
    if code == blas::cublasStatus_t::CUBLAS_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(Failure::Driver(format!("cuBLAS {code:?}")))
    }
}
fn align(n: usize) -> Result<usize> {
    n.checked_next_multiple_of(256).ok_or(Failure::Capacity)
}

impl Engine {
    fn reserve(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.capacity {
            return Err(Failure::Capacity);
        }
        if bytes <= self.allocated {
            return Ok(());
        }
        // SAFETY: all prior launches on the exclusive stream have completed.
        // Release the old scratch allocation before growing to respect the cap.
        unsafe {
            self.sparse.operators = [None, None];
            self.inputs = [None, None];
            self.output = None;
            if self.workspace != 0 {
                check(dr::cuMemFree_v2(self.workspace))?;
                self.workspace = 0;
                self.allocated = 0;
            }
            let mut next = 0;
            check(dr::cuMemAlloc_v2(&mut next, bytes))?;
            self.workspace = next;
            self.allocated = bytes;
        }
        Ok(())
    }
    fn kernel(&mut self, fmt: Option<Format>) -> Result<dr::CUfunction> {
        if let Some(&(_, function)) = self.modules.get(&fmt) {
            return Ok(function);
        }
        // SAFETY: the loader only probes the configured vendor library.
        if !unsafe { cudarc::nvrtc::sys::is_culib_present() } {
            return Err(Failure::Unavailable("NVRTC is unavailable".into()));
        }
        let (source, big) = if let Some(fmt) = fmt {
            let (integer, signed, unsigned, big) = match fmt.component {
                Precision::Integer { bits, signed } => (
                    1,
                    u32::from(signed),
                    Precision::Integer {
                        bits,
                        signed: false,
                    }
                    .cuda(),
                    bits == 128,
                ),
                Precision::F128 => (0, 0, "unsigned int", true),
                _ => (0, 0, "unsigned int", false),
            };
            let (exp, frac) = match fmt.component {
                Precision::F8E5M2 => (5, 2),
                Precision::F16 => (5, 10),
                Precision::BF16 => (8, 7),
                _ => (0, 0),
            };
            let encoded = u32::from(fmt.component.storage_only());
            let body = include_str!("kernels.cu")
                .replace("#include \"encoded.cu\"", include_str!("encoded.cu"))
                .replace("#include \"short.cu\"", include_str!("short.cu"))
                .replace(
                    "#include \"determinant.cu\"",
                    include_str!("determinant.cu"),
                )
                .replace("#include \"integer.cu\"", include_str!("integer.cu"));
            let source = format!(
                "using Raw={};\n#define ENCODED {encoded}\n#define EXPONENT {exp}\n#define FRACTION {frac}\nusing UW={unsigned};\n#define INTEGER {integer}\n#define SIGNED {signed}\n#define COMPLEX {}\n{body}",
                fmt.component.cuda(),
                u32::from(fmt.complex)
            );
            (source, big)
        } else {
            (include_str!("convert.cu").to_owned(), true)
        };
        let options = cudarc::nvrtc::CompileOptions {
            options: if big {
                vec!["--device-int128".into()]
            } else {
                vec![]
            },
            fmad: Some(false),
            ftz: Some(false),
            prec_div: Some(true),
            prec_sqrt: Some(true),
            ..Default::default()
        };
        let ptx = cudarc::nvrtc::compile_ptx_with_opts(source, options)
            .map_err(|e| Failure::Driver(format!("NVRTC {e:?}")))?;
        let image = ptx.as_bytes().ok_or(Failure::Invalid)?;
        if image.last() != Some(&0) {
            return Err(Failure::Invalid);
        }
        let (mut module, mut function) = (null_mut(), null_mut());
        // SAFETY: NVRTC owns this nul-terminated image until loading completes.
        // The module stays live in the map for the lifetime of the function.
        unsafe {
            check(dr::cuModuleLoadData(&mut module, image.as_ptr().cast()))?;
            if let Err(err) = check(dr::cuModuleGetFunction(
                &mut function,
                module,
                c"calculate".as_ptr(),
            )) {
                dr::cuModuleUnload(module);
                return Err(err);
            }
        }
        self.modules.insert(fmt, (module, function));
        Ok(function)
    }
    /// Availability check only. No library handle or allocation is created.
    pub fn has_blas() -> bool {
        // SAFETY: only probes for the dynamically loaded cuBLAS library.
        static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *PRESENT.get_or_init(|| unsafe { blas::is_culib_present() })
    }
    /// Both exact generations and the device byte regions must still agree.
    pub fn has_inputs(&self, keys: [&crate::InputId; 2], sizes: [usize; 2]) -> bool {
        let Ok(offset) = align(sizes[0]) else {
            return false;
        };
        let offsets = [0, offset];
        self.inputs.iter().enumerate().all(|(i, entry)| {
            entry.as_ref().is_some_and(|(id, start, len)| {
                id == keys[i] && *start == offsets[i] && *len == sizes[i]
            })
        })
    }
    fn blas(&mut self) -> Result<bool> {
        if !self.blas.is_null() {
            return Ok(true);
        }
        // SAFETY: the handle is bound once to this engine's private stream.
        unsafe {
            if !Self::has_blas() {
                return Ok(false);
            }
            let mut handle = null_mut();
            library(blas::cublasCreate_v2(&mut handle))?;
            let bound =
                library(blas::cublasSetStream_v2(handle, self.stream.cast())).and_then(|_| {
                    library(blas::cublasSetMathMode(
                        handle,
                        blas::cublasMath_t::CUBLAS_PEDANTIC_MATH,
                    ))
                });
            if let Err(err) = bound {
                blas::cublasDestroy_v2(handle);
                return Err(err);
            }
            self.blas = handle;
        }
        Ok(true)
    }
    /// All input sizes are checked in elements and bytes. A failed launch or
    /// checked numerical error never publishes an output to the host caller.
    pub fn run(&mut self, plan: Plan, x: &[u8], y: &[u8], output: &mut [u8]) -> Result<bool> {
        self.run_cached(plan, x, y, output, [None, None])
            .map(|(blas, _)| blas)
    }
    /// Reuse only inputs that still occupy exactly the same device region.
    /// The caller must issue a fresh generation on any mutable host access.
    pub fn run_cached(
        &mut self,
        plan: Plan,
        x: &[u8],
        y: &[u8],
        output: &mut [u8],
        ids: [Option<crate::InputId>; 2],
    ) -> Result<(bool, usize)> {
        self.submit(plan, Some((x, y)), [x.len(), y.len()], output, ids, None)?
            .ok_or(Failure::Invalid)
    }

    /// Publish a fresh generation for the returned data. A following call
    /// can consume it directly from the workspace while the host retains the
    /// normal synchronous result. No extra device allocation is retained.
    pub fn run_retained(
        &mut self,
        plan: Plan,
        x: &[u8],
        y: &[u8],
        output: &mut [u8],
        ids: [Option<crate::InputId>; 2],
    ) -> Result<(bool, usize, crate::InputId)> {
        let (used, upload) = self.run_cached(plan, x, y, output, ids)?;
        let offset = align(x.len())?
            .checked_add(align(y.len())?)
            .ok_or(Failure::Capacity)?;
        let id = crate::InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        self.output = Some((id.clone(), offset, output.len()));
        Ok((used, upload, id))
    }

    /// Attempt a launch before materializing either host operand. A cache
    /// miss returns None with no kernel submitted or output written.
    pub fn resident(
        &mut self,
        plan: Plan,
        lengths: [usize; 2],
        output: &mut [u8],
        ids: [Option<crate::InputId>; 2],
    ) -> Result<Option<bool>> {
        self.submit(plan, None, lengths, output, ids, None)
            .map(|result| result.map(|(used, _)| used))
    }

    /// Reduce over interleaved axes without changing the order of input
    /// storage. Validate the launch descriptor independently of its caller.
    pub fn reduce_axes(
        &mut self,
        plan: Plan,
        x: &[u8],
        output: &mut [u8],
        id: Option<crate::InputId>,
        axes: &[(usize, bool)],
    ) -> Result<usize> {
        let axes = Axes::new(plan, axes)?;
        self.submit(
            plan,
            Some((x, &[])),
            [x.len(), 0],
            output,
            [id, None],
            Some(&axes),
        )?
        .map(|(_, upload)| upload)
        .ok_or(Failure::Invalid)
    }

    fn submit(
        &mut self,
        plan: Plan,
        host: Option<(&[u8], &[u8])>,
        [nx, ny]: [usize; 2],
        output: &mut [u8],
        ids: [Option<crate::InputId>; 2],
        axes: Option<&Axes>,
    ) -> Result<Option<(bool, usize)>> {
        let shape = plan.check(nx, ny, output.len())?;
        let _bound = self.bind()?;
        let yoff = align(nx)?;
        let zoff = yoff.checked_add(align(ny)?).ok_or(Failure::Capacity)?;
        let status = zoff
            .checked_add(align(output.len())?)
            .ok_or(Failure::Capacity)?;
        let extra = 4 * 1024 * 1024;
        let checked = matches!(plan.format.component, Precision::Integer { .. });
        let dot = matches!(plan.op, Op::Inner | Op::InnerLeft | Op::InnerRight)
            && plan.rows == 1
            && plan.batches == 1;
        let use_blas = (plan.op == Op::Product || dot)
            && plan.library
            && matches!(plan.format.component, Precision::F32 | Precision::F64)
            && status.saturating_add(extra) <= self.capacity
            && self.blas()?;
        self.reserve(
            status
                .checked_add(if use_blas { extra } else { 8 })
                .ok_or(Failure::Capacity)?,
        )?;
        let (a, b, z, err) = (
            self.workspace,
            self.workspace + yoff as u64,
            self.workspace + zoff as u64,
            self.workspace + status as u64,
        );
        let [left, right] = ids;
        let next = [left.map(|id| (id, 0, nx)), right.map(|id| (id, yoff, ny))];
        // Invalidate before submitting any copy. A partially completed or
        // failed request must never leave a reusable entry.
        self.sparse.operators = [None, None];
        let old = std::mem::take(&mut self.inputs);
        let retained = self.output.as_ref().and_then(|(id, offset, len)| {
            (next[0].as_ref().is_some_and(|(x, _, _)| x == id) && *len == nx && *offset >= nx)
                .then_some(*offset)
        });
        let send_x = retained.is_none() && (next[0].is_none() || next[0] != old[0]);
        let send_y = ny != 0 && (next[1].is_none() || next[1] != old[1]);
        let upload = usize::from(send_x) * nx + usize::from(send_y) * ny;

        if host.is_none() && (send_x || send_y) {
            self.inputs = old;
            return Ok(None);
        }
        self.output = None;
        // SAFETY: each region is disjoint and contained in the allocation
        // checked above. Enqueue both inputs and initialization on the same
        // nonblocking stream as the kernel. Drain before any borrow can end,
        // including an early exit during compilation or argument setup.
        unsafe {
            let mut pending = Pending(Some(self.stream));
            if let Some(offset) = retained {
                // The prior result lies beyond the new left input. Move it
                // before any upload or scratch write could overwrite it.
                check(dr::cuMemcpyDtoDAsync_v2(
                    a,
                    self.workspace + offset as u64,
                    nx,
                    self.stream,
                ))?;
            }
            if send_x {
                let x = host.ok_or(Failure::Invalid)?.0;
                check(dr::cuMemcpyHtoDAsync_v2(
                    a,
                    x.as_ptr().cast(),
                    x.len(),
                    self.stream,
                ))?;
            }
            if send_y {
                let y = host.ok_or(Failure::Invalid)?.1;
                check(dr::cuMemcpyHtoDAsync_v2(
                    b,
                    y.as_ptr().cast(),
                    y.len(),
                    self.stream,
                ))?;
            }
            if !use_blas && (checked || matches!(plan.op, Op::Normalize | Op::Min | Op::Max)) {
                check(dr::cuMemsetD8Async(err, 255, 8, self.stream))?;
            }
            if use_blas {
                library(blas::cublasSetWorkspace_v2(self.blas, err as *mut _, extra))?;
                // C^T = B^T A^T permits row-major operands without transposition.
                let nn = blas::cublasOperation_t::CUBLAS_OP_N;
                let (m, n, k) = (shape.rows as i32, shape.cols as i32, shape.inner as i32);
                let result = if dot {
                    use blas::cublasPointerMode_t::*;
                    library(blas::cublasSetPointerMode_v2(
                        self.blas,
                        CUBLAS_POINTER_MODE_DEVICE,
                    ))?;
                    // cuBLAS conjugates the first vector. Swapping the inputs
                    // implements the convention that conjugates the right one.
                    let (x, y) = if plan.op == Op::InnerRight {
                        (b, a)
                    } else {
                        (a, b)
                    };
                    macro_rules! dot {
                        ($call:ident) => {
                            blas::$call(
                                self.blas,
                                k,
                                x as *const _,
                                1,
                                y as *const _,
                                1,
                                z as *mut _,
                            )
                        };
                    }
                    let code = match (plan.format.component, plan.format.complex, plan.op) {
                        (
                            Precision::F8E4M3FN
                            | Precision::F128
                            | Precision::F16
                            | Precision::BF16
                            | Precision::F8E5M2
                            | Precision::Integer { .. },
                            _,
                            _,
                        ) => unreachable!(),
                        (Precision::F32, false, _) => dot!(cublasSdot_v2),
                        (Precision::F64, false, _) => dot!(cublasDdot_v2),
                        (Precision::F32, true, Op::Inner) => dot!(cublasCdotu_v2),
                        (Precision::F64, true, Op::Inner) => dot!(cublasZdotu_v2),
                        (Precision::F32, true, _) => dot!(cublasCdotc_v2),
                        (Precision::F64, true, _) => dot!(cublasZdotc_v2),
                    };
                    library(blas::cublasSetPointerMode_v2(
                        self.blas,
                        CUBLAS_POINTER_MODE_HOST,
                    ))?;
                    code
                } else {
                    macro_rules! gemm {
                        ($single:ident,$batched:ident,$one:expr,$zero:expr) => {
                            if plan.batches == 1 {
                                blas::$single(
                                    self.blas,
                                    nn,
                                    nn,
                                    n,
                                    m,
                                    k,
                                    &$one,
                                    b as *const _,
                                    n,
                                    a as *const _,
                                    k,
                                    &$zero,
                                    z as *mut _,
                                    n,
                                )
                            } else {
                                // The checked plan bounds each complete batch
                                // and all batch strides in elements.
                                blas::$batched(
                                    self.blas,
                                    nn,
                                    nn,
                                    n,
                                    m,
                                    k,
                                    &$one,
                                    b as *const _,
                                    n,
                                    i64::from(n) * i64::from(k),
                                    a as *const _,
                                    k,
                                    i64::from(k) * i64::from(m),
                                    &$zero,
                                    z as *mut _,
                                    n,
                                    i64::from(n) * i64::from(m),
                                    plan.batches as i32,
                                )
                            }
                        };
                    }
                    match (plan.format.component, plan.format.complex) {
                        (
                            Precision::F8E4M3FN
                            | Precision::F128
                            | Precision::F16
                            | Precision::BF16
                            | Precision::F8E5M2
                            | Precision::Integer { .. },
                            _,
                        ) => unreachable!(),
                        (Precision::F32, false) => {
                            gemm!(cublasSgemm_v2, cublasSgemmStridedBatched, 1., 0.)
                        }
                        (Precision::F64, false) => {
                            gemm!(cublasDgemm_v2, cublasDgemmStridedBatched, 1., 0.)
                        }
                        (Precision::F32, true) => gemm!(
                            cublasCgemm_v2,
                            cublasCgemmStridedBatched,
                            blas::float2 { x: 1., y: 0. },
                            blas::float2 { x: 0., y: 0. }
                        ),
                        (Precision::F64, true) => gemm!(
                            cublasZgemm_v2,
                            cublasZgemmStridedBatched,
                            blas::double2 { x: 1., y: 0. },
                            blas::double2 { x: 0., y: 0. }
                        ),
                    }
                };
                if let Err(e) = library(result) {
                    dr::cuStreamSynchronize(self.stream);
                    return Err(e);
                }
            } else {
                let function = self.kernel(Some(plan.format))?;
                let tree = axes.is_none()
                    && !checked
                    && !plan.format.component.short()
                    && plan.library
                    && matches!(plan.op, Op::Sum | Op::ColumnSum)
                    && shape.inner >= 256
                    && shape.n <= 65535;
                let op = plan.op as u32
                    + if axes.is_some() {
                        200
                    } else if tree {
                        100
                    } else {
                        0
                    };
                static LINEAR: Axes = Axes::LINEAR;
                let axes = axes.unwrap_or(&LINEAR);
                macro_rules! arg {
                    ($v:expr) => {
                        std::ptr::from_ref(&$v).cast_mut().cast()
                    };
                }
                let mut args = [
                    arg!(a),
                    arg!(b),
                    arg!(z),
                    arg!(err),
                    arg!(shape.n),
                    arg!(shape.y),
                    arg!(shape.rows),
                    arg!(shape.inner),
                    arg!(shape.cols),
                    arg!(op),
                    arg!(*axes),
                ];
                let count = if plan.op == Op::Normalize {
                    shape.n / shape.inner
                } else {
                    shape.n
                };
                check(dr::cuLaunchKernel(
                    function,
                    if tree || (plan.op == Op::Determinant && shape.inner >= 3) {
                        count
                    } else {
                        count.div_ceil(256)
                    },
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
            if !use_blas && (checked || matches!(plan.op, Op::Normalize | Op::Min | Op::Max)) {
                let mut code = u64::MAX;
                check(dr::cuMemcpyDtoH_v2(
                    std::ptr::from_mut(&mut code).cast(),
                    err,
                    8,
                ))?;
                if code != u64::MAX {
                    if plan.op == Op::Product {
                        return Err(Failure::Product {
                            output: (code >> 33) as usize,
                            term: ((code >> 2) & 0x7fff_ffff) as usize,
                            code: (code & 3) as u32,
                        });
                    }
                    return Err(Failure::Arithmetic {
                        index: (code >> 8) as usize,
                        code: (code & 255) as u32,
                    });
                }
            }
            check(dr::cuMemcpyDtoH_v2(
                output.as_mut_ptr().cast(),
                z,
                output.len(),
            ))?;
        }
        // Elimination writes to the input workspace, so its original
        // generation cannot be reused by a subsequent operation.
        if plan.op != Op::Determinant || shape.inner < 3 {
            self.inputs = next;
        }
        Ok(Some((use_blas, upload)))
    }
}
