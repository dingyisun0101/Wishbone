//! Context, streams and a reusable, quota-bound allocation.
//! Each engine is accessed with exclusive ownership. Restore the caller's CUDA
//! context on all exits, including failures during initialization.
use crate::{Failure, Format, Op, Plan, Precision, Result, plan::Axes};
use cudarc::{cublas::sys as blas, driver::sys as dr};
use std::ptr::null_mut;
#[cfg(test)]
mod axis_probe;
#[cfg(test)]
mod product_probe;
#[cfg(test)]
mod transpose_probe;
#[cfg(test)]
mod tree_probe;

#[derive(Clone, Copy, Debug)]
pub struct Device {
    pub ordinal: usize,
    pub memory: usize,
    pub units: usize,
    pub fp32_to_fp64: u32,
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
                let mut ratio=0;
                check(dr::cuDeviceGetAttribute(
                    &mut ratio, dr::CUdevice_attribute::CU_DEVICE_ATTRIBUTE_SINGLE_TO_DOUBLE_PRECISION_PERF_RATIO,d,
                ))?;
                Ok(Device {
                    fp32_to_fp64: ratio.max(0) as u32,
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
/// A host result can outlive its stream. Arc retains the allocating context
/// until both the engine and all its pages are gone. Serialize binding that
/// context on different threads, including while releasing host memory.
#[derive(Debug)]
struct Context {
    device: dr::CUdevice,
    handle: dr::CUcontext,
    green: dr::CUgreenCtx,
    bound: BindingLock,
}
// SAFETY: handles are immutable after initialization. Binding requires the
// mutex. Only the final owner can destroy the context.
unsafe impl Send for Context {}
unsafe impl Sync for Context {}

impl Context {
    fn bind(&self) -> Result<Binding<'_>> {
        let locked = self.bound.acquire();
        // SAFETY: the binding holds exclusive access and borrows this context.
        unsafe {
            check(dr::cuCtxPushCurrent_v2(self.handle))?;
        }
        Ok(Binding { _locked: locked })
    }
}
impl Drop for Context {
    fn drop(&mut self) {
        // SAFETY: the final owner releases its matching resource, including
        // a partially constructed green context on initialization failure.
        unsafe {
            if !self.green.is_null() {
                dr::cuGreenCtxDestroy(self.green);
            } else if !self.handle.is_null() {
                dr::cuDevicePrimaryCtxRelease_v2(self.device);
            }
        }
    }
}
mod binding;
use binding::{BindingGuard, BindingLock};
struct Binding<'a> {
    _locked: BindingGuard<'a>,
}
impl Drop for Binding<'_> {
    fn drop(&mut self) {
        // SAFETY: every Binding follows exactly one successful push.
        let mut ctx = null_mut();
        unsafe {
            dr::cuCtxPopCurrent_v2(&mut ctx);
        }
    }
}
mod cache;
use cache::{Cache, Key};
use std::sync::Arc;
#[derive(Default)]
struct Options<'a> {
    local: bool,
    axes: Option<&'a Axes>,
    rows: Option<&'a Arc<[usize]>>,
    windows: Option<[usize; 2]>,
    copied: Option<crate::Copied>,
    result: Option<&'a crate::InputId>,
}
mod local;
#[cfg(feature = "realtime")]
mod realtime;
pub use local::{Border, Formula, Instruction, RealFunction};
#[cfg(feature = "realtime")]
pub use realtime::ResidentLocal;
mod conversion;
mod download;
pub use download::{Destination, HostBlock, Pinned, Target};
mod fourier;
mod norm;
mod sparse;
pub use conversion::{Encoding, Gather};
pub use sparse::{Csr, Operator, SparseMode};
pub struct Engine {
    transform: Option<fourier::Transform>,
    modules: std::collections::HashMap<Option<Format>, (dr::CUmodule, dr::CUfunction)>,
    context: Arc<Context>,
    stream: dr::CUstream,
    blas: blas::cublasHandle_t,
    #[cfg(test)]
    force_gemm: bool,
    #[cfg(test)]
    force_tiles: Option<bool>,
    #[cfg(test)]
    force_mapped_tree: Option<bool>,
    #[cfg(test)]
    force_scalar_tree: Option<bool>,
    sparse: sparse::Sparse,
    workspace: dr::CUdeviceptr,
    dense: Cache,
    #[cfg(feature = "realtime")]
    resident: Arc<std::sync::atomic::AtomicUsize>,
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
            context: Arc::new(Context {
                device: 0,
                handle: null_mut(),
                green: null_mut(),
                bound: BindingLock::default(),
            }),
            stream: null_mut(),
            transform: None,
            blas: null_mut(),
            #[cfg(test)]
            force_gemm: false,
            #[cfg(test)]
            force_tiles: None,
            #[cfg(test)]
            force_mapped_tree: None,
            #[cfg(test)]
            force_scalar_tree: None,
            sparse: Default::default(),
            workspace: 0,
            dense: Cache::default(),
            #[cfg(feature = "realtime")]
            resident: Arc::default(),
            allocated: 0,
            capacity,
            units: info.units,
        };
        // SAFETY: use handles returned by the same driver and the matching
        // resource tag. The partial engine owns each successfully created handle.
        unsafe {
            let ctx = Arc::get_mut(&mut e.context).expect("private context");
            check(dr::cuDeviceGet(&mut ctx.device, ordinal as i32))?;
            if limit == info.units {
                check(dr::cuDevicePrimaryCtxRetain(&mut ctx.handle, ctx.device))?;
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
                    ctx.device,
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
                check(dr::cuGreenCtxCreate(&mut ctx.green, desc, ctx.device, 1))?;
                check(dr::cuCtxFromGreenCtx(&mut ctx.handle, ctx.green))?;
            }
            let _bound = ctx.bind()?;
            if ctx.green.is_null() {
                check(dr::cuStreamCreate(&mut e.stream, 1))?;
            } else {
                check(dr::cuGreenCtxStreamCreate(&mut e.stream, ctx.green, 1, 0))?;
            }
        }
        Ok(e)
    }
    pub fn units(&self) -> usize {
        self.units
    }
    pub fn allocated(&self) -> usize {
        self.allocated + self.resident_bytes()
    }
    fn resident_bytes(&self) -> usize {
        #[cfg(feature = "realtime")]
        {
            self.resident.load(std::sync::atomic::Ordering::Acquire)
        }
        #[cfg(not(feature = "realtime"))]
        {
            0
        }
    }
    // Prepared plans own dedicated buffers outside the ordinary scratch cache.
    fn workspace_limit(&self) -> usize {
        self.capacity - self.resident_bytes()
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
            if !self.context.handle.is_null()
                && let Ok(_binding) = self.context.bind()
            {
                if !self.stream.is_null() {
                    dr::cuStreamSynchronize(self.stream);
                }
                if let Some(fft) = self.transform.take() {
                    fft.destroy();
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
    // Called only with the context bound and all ordinary submissions complete.
    fn release_workspace(&mut self) -> Result<()> {
        // SAFETY: exclusive ownership excludes any active borrower of the cache.
        unsafe {
            self.sparse.operators = [None, None];
            self.dense = Cache::default();
            if self.workspace != 0 {
                check(dr::cuMemFree_v2(self.workspace))?;
                self.workspace = 0;
                self.allocated = 0;
            }
        }
        Ok(())
    }
    fn reserve(&mut self, bytes: usize) -> Result<()> {
        if bytes > self.workspace_limit() {
            return Err(Failure::Capacity);
        }
        if bytes <= self.allocated {
            return Ok(());
        }
        // SAFETY: all prior launches on the exclusive stream have completed.
        // Release the old scratch allocation before growing to respect the cap.
        unsafe {
            self.release_workspace()?;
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
        let (module, function) = Self::compile(fmt)?;
        self.modules.insert(fmt, (module, function));
        Ok(function)
    }
    fn compile(fmt: Option<Format>) -> Result<(dr::CUmodule, dr::CUfunction)> {
        if !Self::has_compiler() {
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
            let cartesian = if fmt.component == Precision::F64 && !fmt.complex {
                include_str!("cartesian.cu")
            } else {
                ""
            };
            let body = include_str!("kernels.cu")
                .replace("#include \"cartesian.cu\"", cartesian)
                .replace("#include \"local.cu\"", include_str!("local.cu"))
                .replace("#include \"sampling.cu\"", include_str!("sampling.cu"))
                .replace("#include \"transpose.cu\"", include_str!("transpose.cu"))
                .replace("#include \"product.cu\"", include_str!("product.cu"))
                .replace("#include \"extrema.cu\"", include_str!("extrema.cu"))
                .replace("#include \"reduction.cu\"", include_str!("reduction.cu"))
                .replace("#include \"norm.cu\"", include_str!("norm.cu"))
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
        // The caller owns the module for the lifetime of the function.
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
        Ok((module, function))
    }
    /// Avoid loading cuBLAS to select a kernel implemented through NVRTC.
    pub fn has_compiler() -> bool {
        static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        // SAFETY: the loader probes the configured vendor library.
        *PRESENT.get_or_init(|| unsafe { cudarc::nvrtc::sys::is_culib_present() })
    }
    /// Availability check only. No library handle or allocation is created.
    pub fn has_blas() -> bool {
        // SAFETY: only probes for the dynamically loaded cuBLAS library.
        static PRESENT: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *PRESENT.get_or_init(|| unsafe { blas::is_culib_present() })
    }
    /// All requested generations and the device byte regions must still agree.
    pub fn has_inputs<const N: usize>(
        &self,
        keys: [&crate::InputId; N],
        sizes: [usize; N],
    ) -> bool {
        keys.into_iter()
            .zip(sizes)
            .all(|(id, n)| self.dense.contains(&Key::data(id), n))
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
        mut output: impl Destination,
        ids: [Option<crate::InputId>; 2],
    ) -> Result<(bool, usize)> {
        self.submit(
            plan,
            Some((x, y)),
            [x.len(), y.len()],
            &mut output,
            ids,
            Options::default(),
        )?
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
        self.run_aligned(plan, x, y, output, ids, None)
    }

    /// Initialize the result of a zero operator on the selected device.
    /// Keep disjoint reusable inputs when the workspace permits.
    pub fn zero(&mut self, mut output: impl Destination) -> Result<()> {
        let bytes = output.byte_len()?;
        if bytes == 0 {
            return Ok(());
        }
        let context = self.context.clone();
        let _bound = context.bind()?;
        self.reserve(bytes)?;
        let layout = self
            .dense
            .plan([None, None, None], [0, 0, 0, bytes, 0], self.allocated)?;
        let result = self.workspace + layout.offsets()[3] as u64;
        self.sparse.operators = [None, None];
        self.dense.begin(&layout);
        // SAFETY: the checked layout contains the entire output interval.
        // The stream finishes the fill before receive publishes any bytes.
        unsafe {
            let mut pending = Pending(Some(self.stream));
            check(dr::cuMemsetD8Async(result, 0, bytes, self.stream))?;
            check(dr::cuStreamSynchronize(self.stream))?;
            pending.0 = None;
            output.receive(result)
        }
    }

    /// Apply a binary operation to two overlapping windows in one
    /// immutable region. Starts are element offsets from the union's base.
    /// A device copy may populate part of the union when its original
    /// immutable interval is still available. The output stays disjoint.
    pub fn run_windows(
        &mut self,
        plan: Plan,
        source: &[u8],
        starts: [usize; 2],
        mut output: impl Destination,
        source_id: crate::InputId,
        copied: Option<crate::Copied>,
    ) -> Result<(bool, usize, crate::InputId)> {
        let id = crate::InputId::fresh();
        let (used, upload) = self
            .submit(
                plan,
                Some((source, &[])),
                [source.len(), 0],
                &mut output,
                [Some(source_id), None],
                Options {
                    windows: Some(starts),
                    copied,
                    result: Some(&id),
                    ..Default::default()
                },
            )?
            .ok_or(Failure::Invalid)?;
        Ok((used, upload, id))
    }

    /// Whether an additional row lookup table fits alongside three
    /// equally sized numerical buffers and the device status word.
    pub fn fits_alignment(&self, bytes: usize, rows: usize) -> bool {
        size_of::<usize>() == 8
            && align(bytes)
                .ok()
                .and_then(|s| s.checked_mul(3))
                .and_then(|s| s.checked_add(align(rows.checked_mul(8)?).ok()?))
                .and_then(|s| s.checked_add(8))
                .is_some_and(|s| s <= self.workspace_limit())
    }
    /// The right operand can stay in its own order. A leading member map
    /// lives in the same bounded allocation as the numerical operands.
    pub fn run_aligned(
        &mut self,
        plan: Plan,
        x: &[u8],
        y: &[u8],
        mut output: impl Destination,
        ids: [Option<crate::InputId>; 2],
        rows: Option<&Arc<[usize]>>,
    ) -> Result<(bool, usize, crate::InputId)> {
        let id = crate::InputId::fresh();
        let options = Options {
            rows,
            result: Some(&id),
            ..Default::default()
        };
        let (used, upload) = self
            .submit(
                plan,
                Some((x, y)),
                [x.len(), y.len()],
                &mut output,
                ids,
                options,
            )?
            .ok_or(Failure::Invalid)?;
        Ok((used, upload, id))
    }

    /// Attempt a launch before materializing either host operand. A cache
    /// miss returns None with no kernel submitted or output written.
    pub fn resident(
        &mut self,
        plan: Plan,
        lengths: [usize; 2],
        output: impl Destination,
        ids: [Option<crate::InputId>; 2],
    ) -> Result<Option<bool>> {
        self.resident_result(plan, lengths, output, ids)
            .map(|v| v.map(|(used, _)| used))
    }
    pub fn resident_result(
        &mut self,
        plan: Plan,
        lengths: [usize; 2],
        mut output: impl Destination,
        ids: [Option<crate::InputId>; 2],
    ) -> Result<Option<(bool, crate::InputId)>> {
        let id = crate::InputId::fresh();
        let options = Options {
            result: Some(&id),
            ..Default::default()
        };
        let result = self.submit(plan, None, lengths, &mut output, ids, options)?;
        Ok(result.map(|(used, _)| (used, id)))
    }

    /// Reduce over interleaved axes without changing the order of input
    /// storage. Validate the launch descriptor independently of its caller.
    pub fn reduce_axes(
        &mut self,
        plan: Plan,
        x: &[u8],
        mut output: impl Destination,
        id: Option<crate::InputId>,
        axes: &[(usize, bool)],
    ) -> Result<(usize, crate::InputId)> {
        let axes = Axes::new(plan, axes)?;
        let result = crate::InputId::fresh();
        self.submit(
            plan,
            Some((x, &[])),
            [x.len(), 0],
            &mut output,
            [id, None],
            Options {
                axes: Some(&axes),
                result: Some(&result),
                ..Default::default()
            },
        )?
        .map(|(_, upload)| (upload, result))
        .ok_or(Failure::Invalid)
    }

    fn submit(
        &mut self,
        plan: Plan,
        host: Option<(&[u8], &[u8])>,
        [nx, ny]: [usize; 2],
        output: &mut dyn Destination,
        ids: [Option<crate::InputId>; 2],
        options: Options<'_>,
    ) -> Result<Option<(bool, usize)>> {
        let output_bytes = output.byte_len()?;
        let Options {
            axes,
            rows,
            result,
            windows,
            copied,
            local,
        } = options;
        if local != (plan.op == Op::Local) {
            return Err(Failure::Invalid);
        }
        if let Some(copy) = &copied
            && (windows.is_none()
                || copy.len == 0
                || copy
                    .start
                    .checked_add(copy.len)
                    .and_then(|end| end.checked_mul(plan.format.width()))
                    .is_none_or(|end| end > nx))
        {
            return Err(Failure::Invalid);
        }
        let shape = if let Some([left, right]) = windows {
            let delta = left
                .max(right)
                .checked_mul(plan.format.width())
                .ok_or(Failure::Invalid)?;
            if !matches!(plan.op, Op::Add | Op::Subtract | Op::Multiply | Op::Divide)
                || rows.is_some()
                || axes.is_some()
                || ny != 0
                || left.min(right) != 0
                || delta >= output_bytes
                || delta.checked_add(output_bytes) != Some(nx)
            {
                return Err(Failure::Invalid);
            }
            plan.check(output_bytes, output_bytes, output_bytes)?
        } else {
            plan.check(nx, ny, output_bytes)?
        };
        let row_bytes = rows.map_or(0, |map| size_of_val(map.as_ref()));
        let row_width = if let Some(map) = rows {
            if !matches!(plan.op, Op::Add | Op::Subtract | Op::Multiply | Op::Divide)
                || size_of::<usize>() != 8
                || nx != ny
                || map.is_empty()
                || !(shape.n as usize).is_multiple_of(map.len())
            {
                return Err(Failure::Invalid);
            }
            shape.n / map.len() as u32
        } else {
            0
        };
        let context = self.context.clone();
        let _bound = context.bind()?;
        let status = [nx, ny, row_bytes, output_bytes]
            .into_iter()
            .try_fold(0usize, |total, len| {
                total.checked_add(align(len)?).ok_or(Failure::Capacity)
            })?;
        let extra = 4 * 1024 * 1024;
        let checked = matches!(plan.format.component, Precision::Integer { .. })
            || matches!(plan.op, Op::Multiply | Op::Divide | Op::Local | Op::Sample);
        let reduction = if plan.op == Op::Product && plan.rows == 1 && plan.cols == 1 {
            Op::Inner
        } else {
            plan.op
        };
        let dot = matches!(reduction, Op::Inner | Op::InnerLeft | Op::InnerRight)
            && plan.rows == 1
            && plan.batches == 1;
        // Very short real transforms have too little work per vector
        // for a general GEMM on a tall, narrow family.
        let short_transform = plan.op == Op::SharedMatrix
            && !plan.format.complex
            && plan.rows <= 4
            && plan.inner <= 4;
        let single_norm = plan.op == Op::Norm && plan.rows == 1 && plan.batches == 1;
        let vectors = plan.op == Op::Product
            && plan.batches > 1
            && plan.cols == 1
            && plan.rows >= 2
            && !plan.library
            && !plan.format.complex
            && plan.format.component == Precision::F64
            && (16..=64).contains(&plan.inner);
        let use_blas = !short_transform
            && (matches!(plan.op, Op::Product | Op::SharedMatrix) || dot || single_norm)
            && plan.library
            && matches!(plan.format.component, Precision::F32 | Precision::F64)
            && status.saturating_add(extra) <= self.workspace_limit()
            && self.blas()?;
        // Mapped reductions can choose a lane per output or a tree.
        // Resource allocation affects this choice only in ordinary mode.
        let tree = !use_blas
            && matches!(plan.format.component, Precision::F32 | Precision::F64)
            && matches!(
                reduction,
                Op::Sum
                    | Op::ColumnSum
                    | Op::Inner
                    | Op::InnerLeft
                    | Op::InnerRight
                    | Op::ReduceProduct
                    | Op::Min
                    | Op::Max
            )
            && axes.map_or(shape.inner >= 256, |a| a.use_tree(plan, self.units));
        #[cfg(test)]
        let tree =
            if axes.is_some() && matches!(plan.format.component, Precision::F32 | Precision::F64) {
                self.force_mapped_tree.unwrap_or(tree)
            } else {
                tree
            };
        let extrema = tree && matches!(reduction, Op::Min | Op::Max);
        let mut tiles = if tree && shape.n <= 128 {
            shape.inner.div_ceil(4096).min(256)
        } else {
            1
        };
        // Min and max keep a separate status word and one original
        // input position per tile to break ties in canonical order.
        let partials = if extrema {
            (shape.n as usize)
                .checked_mul(tiles as usize * size_of::<u32>())
                .and_then(|n| n.checked_add(8))
        } else {
            output_bytes.checked_mul(tiles as usize)
        }
        .ok_or(Failure::Capacity)?;
        if status.saturating_add(partials) > self.workspace_limit() {
            tiles = 1;
        }
        let norm = if use_blas {
            None
        } else {
            norm::Norm::prepare(plan, self.workspace_limit().saturating_sub(status))
        };
        let fourier = matches!(plan.op, Op::FourierForward | Op::FourierInverse);
        let scratch = if fourier {
            fourier::Transform::prepare(self, plan)?.max(8)
        } else if let Some(ref norm) = norm {
            norm.scratch
        } else if use_blas {
            extra
        } else if tiles > 1 {
            partials
        } else {
            8
        };
        let need = status.checked_add(scratch).ok_or(Failure::Capacity)?;
        // A remapped binary update often follows a scaling operation.
        // Leave space for one further input and two small scratch regions
        // when affordable. A failed optional reservation cannot prevent
        // the compact plan from running.
        if need > self.allocated {
            let spare = if rows.is_some() || windows.is_some() {
                align(nx)?.min(64 << 20) + 512
            } else if use_blas {
                // The contiguous cuBLAS scratch region can otherwise
                // displace a previous result after a short chain. Leave
                // space for another set of operands, under a fixed cap.
                status.clamp(cache::KEEP * align(1)?, 1 << 20)
            } else {
                0
            };
            let goal = need.saturating_add(spare);
            if goal > self.workspace_limit() || goal == need {
                self.reserve(need)?;
            } else {
                match self.reserve(goal) {
                    Err(Failure::Capacity) => self.reserve(need)?,
                    other => other?,
                }
            }
        }
        let keys = [
            ids[0].as_ref().map(Key::data),
            ids[1].as_ref().map(Key::data),
            rows.map(|v| Key::Rows(Arc::downgrade(v))),
        ];
        let layout = self.dense.plan(
            keys,
            [nx, ny, row_bytes, output_bytes, scratch],
            self.allocated,
        )?;
        let [send_x, send_y, send_map] = layout.send;
        let reuse = copied.as_ref().filter(|_| send_x).and_then(|copy| {
            let bytes = copy.len * plan.format.width();
            let from = self.dense.copy_source(copy, bytes, &layout)?;
            Some((copy.start * plan.format.width(), from, bytes))
        });
        let upload = layout.upload() - reuse.map_or(0, |(_, _, len)| len);
        if host.is_none() && upload != 0 {
            return Ok(None);
        }
        // Each immutable map is checked before its first device transfer.
        // A weak reference prevents address reuse after the host drops it.
        if send_map
            && let Some(map) = rows
            && map.iter().any(|&i| i >= map.len())
        {
            return Err(Failure::Invalid);
        }
        let [a, b, indices, z, err] = layout.offsets().map(|off| self.workspace + off as u64);
        // A dot can bypass the device result only if the caller releases
        // it. The ordered vector kernel always writes the device result
        // and can also write a complete, exclusive host allocation.
        let host_output = match output.pinned_block() {
            Some(block) if vectors => block.vector_address(self)?,
            Some(block) if use_blas && dot && result.is_none() => block.address(self),
            _ => None,
        };
        self.sparse.operators = [None, None];
        self.dense.begin(&layout);
        // SAFETY: Cache::plan assigns disjoint, aligned intervals fully
        // contained in the allocation. All borrowed slices live until the
        // exclusive stream drains, including on early exits.
        unsafe {
            let mut pending = Pending(Some(self.stream));
            if send_map && let Some(map) = rows {
                check(dr::cuMemcpyHtoDAsync_v2(
                    indices,
                    map.as_ptr().cast(),
                    row_bytes,
                    self.stream,
                ))?;
            }
            if send_x {
                let x = host.ok_or(Failure::Invalid)?.0;
                // The checked destination interval is within x. The
                // original cache interval cannot overlap this plan.
                let (start, from, bytes) = reuse.unwrap_or((0, 0, 0));
                if start > 0 {
                    check(dr::cuMemcpyHtoDAsync_v2(
                        a,
                        x.as_ptr().cast(),
                        start,
                        self.stream,
                    ))?;
                }
                if bytes > 0 {
                    check(dr::cuMemcpyDtoDAsync_v2(
                        a + start as u64,
                        self.workspace + from as u64,
                        bytes,
                        self.stream,
                    ))?;
                }
                let end = start + bytes;
                if end < x.len() {
                    check(dr::cuMemcpyHtoDAsync_v2(
                        a + end as u64,
                        x[end..].as_ptr().cast(),
                        x.len() - end,
                        self.stream,
                    ))?;
                }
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
            // Both starts were checked against the exact union length.
            // These aliased slices are read-only for the four pointwise
            // operators and the output lies outside the entire union.
            let [a, b] = windows.map_or([a, b], |starts| {
                starts.map(|p| a + (p * plan.format.width()) as u64)
            });
            if !use_blas && (checked || matches!(plan.op, Op::Normalize | Op::Min | Op::Max)) {
                check(dr::cuMemsetD8Async(err, 255, 8, self.stream))?;
            }
            if fourier {
                self.transform.as_ref().ok_or(Failure::Invalid)?.execute(
                    a,
                    z,
                    err,
                    plan.op == Op::FourierInverse,
                )?;
            } else if let Some(norm) = norm {
                norm.launch(self, plan.format, a, z, err)?;
            } else if use_blas {
                library(blas::cublasSetWorkspace_v2(self.blas, err as *mut _, extra))?;
                // C^T = B^T A^T permits row-major operands without transposition.
                let nn = blas::cublasOperation_t::CUBLAS_OP_N;
                let (m, n, k) = (shape.rows as i32, shape.cols as i32, shape.inner as i32);
                let result = if dot || single_norm {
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
                                host_output.unwrap_or(z) as *mut _,
                            )
                        };
                    }
                    macro_rules! length {
                        ($call:ident) => {
                            blas::$call(self.blas, k, x as *const _, 1, z as *mut _)
                        };
                    }
                    let code = match (plan.format.component, plan.format.complex, reduction) {
                        (Precision::F32, false, Op::Norm) => length!(cublasSnrm2_v2),
                        (Precision::F64, false, Op::Norm) => length!(cublasDnrm2_v2),
                        (Precision::F32, true, Op::Norm) => length!(cublasScnrm2_v2),
                        (Precision::F64, true, Op::Norm) => length!(cublasDznrm2_v2),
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
                    let gemv = plan.op == Op::Product && plan.batches == 1 && n == 1;
                    #[cfg(test)]
                    let gemv = gemv && !self.force_gemm;
                    macro_rules! gemm {
                        ($single:ident,$batched:ident,$vector:ident,$one:expr,$zero:expr) => {
                            if plan.op == Op::SharedMatrix {
                                // Column-major cuBLAS sees A as k by m and
                                // the vector family as k by batches. Use a
                                // plain transpose even for complex values.
                                blas::$single(
                                    self.blas,
                                    blas::cublasOperation_t::CUBLAS_OP_T,
                                    nn,
                                    m,
                                    plan.batches as i32,
                                    k,
                                    &$one,
                                    a as *const _,
                                    k,
                                    b as *const _,
                                    k,
                                    &$zero,
                                    z as *mut _,
                                    m,
                                )
                            } else if gemv {
                                // Row-major A is k by m to cuBLAS. Transpose,
                                // without conjugation, to apply A to b.
                                blas::$vector(
                                    self.blas,
                                    blas::cublasOperation_t::CUBLAS_OP_T,
                                    k,
                                    m,
                                    &$one,
                                    a as *const _,
                                    k,
                                    b as *const _,
                                    1,
                                    &$zero,
                                    z as *mut _,
                                    1,
                                )
                            } else if plan.batches == 1 {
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
                            gemm!(
                                cublasSgemm_v2,
                                cublasSgemmStridedBatched,
                                cublasSgemv_v2,
                                1.,
                                0.
                            )
                        }
                        (Precision::F64, false) => {
                            gemm!(
                                cublasDgemm_v2,
                                cublasDgemmStridedBatched,
                                cublasDgemv_v2,
                                1.,
                                0.
                            )
                        }
                        (Precision::F32, true) => gemm!(
                            cublasCgemm_v2,
                            cublasCgemmStridedBatched,
                            cublasCgemv_v2,
                            blas::float2 { x: 1., y: 0. },
                            blas::float2 { x: 0., y: 0. }
                        ),
                        (Precision::F64, true) => gemm!(
                            cublasZgemm_v2,
                            cublasZgemmStridedBatched,
                            cublasZgemv_v2,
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
                let mut function = self.kernel(Some(plan.format))?;
                // Only wide F32 products amortize the barriers and
                // per-block shared memory. F64 benefits more from keeping
                // one independent accumulator per lane on the measured GPU.
                let tiled = plan.format.component == Precision::F32
                    && ((plan.rows >= 64
                        && plan.cols >= 64
                        && plan.inner >= 64
                        && plan.rows.saturating_mul(plan.cols) >= 65536)
                        || (plan.batches > 1
                            && shape.n >= 8192
                            && plan.rows.min(plan.cols) >= 32
                            && plan.inner >= 32
                            && plan.rows.max(plan.cols).max(plan.inner)
                                <= if plan.format.complex { 112 } else { 64 }));
                #[cfg(test)]
                let tiled = self.force_tiles.unwrap_or(tiled);
                let tiled = tiled
                    && plan.op == Op::Product
                    && plan.cols > 1
                    && matches!(plan.format.component, Precision::F32 | Precision::F64);
                let transposed = plan.rows.min(plan.inner) >= 32 && shape.n >= 65536;
                #[cfg(test)]
                let transposed = self.force_tiles.unwrap_or(transposed);
                let transposed = transposed
                    && matches!(plan.op, Op::Transpose | Op::Adjoint)
                    && matches!(plan.format.component, Precision::F32 | Precision::F64);
                let vector_host = host_output.unwrap_or(0);
                let mapped = axes.is_some()
                    && matches!(plan.format.component, Precision::F32 | Precision::F64);
                // Keep the generic kernel for long F64 sums and inner
                // products. At that width the shuffles stop paying back.
                let shuffle = plan.format.component == Precision::F32
                    || reduction == Op::ReduceProduct
                    || shape.inner <= 262_144;
                #[cfg(test)]
                let shuffle = self.force_scalar_tree.unwrap_or(shuffle);
                let scalar = shuffle && tree && !extrema && shape.n == 1 && !mapped;
                if local
                    || plan.op == Op::Sample
                    || tiled
                    || transposed
                    || mapped
                    || scalar
                    || vectors
                {
                    let module = self
                        .modules
                        .get(&Some(plan.format))
                        .ok_or(Failure::Invalid)?
                        .0;
                    // The vector kernel uses the status slot for an optional
                    // second output. All other specialized kernels take a
                    // prefix of calculate's arguments. Plan::check validates
                    // the complete output size and all batch offsets.
                    let entry = if vectors {
                        c"ordered_vectors"
                    } else if plan.op == Op::Sample {
                        c"sample_indexed"
                    } else if local {
                        c"local_formula"
                    } else if transposed {
                        c"transpose_tiles"
                    } else if tiled {
                        c"ordered_tiles"
                    } else if scalar {
                        c"scalar_tree"
                    } else if tree {
                        c"mapped_tree"
                    } else {
                        c"mapped_serial"
                    };
                    check(dr::cuModuleGetFunction(
                        &mut function,
                        module,
                        entry.as_ptr(),
                    ))?;
                }
                let code = if tree { reduction } else { plan.op };
                let op = code as u32
                    + if tree {
                        100
                    } else if axes.is_some() {
                        200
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
                // Reduction kernels use the column argument for the tile
                // count. Their input stride is already in rows and inner.
                let columns = if tree { tiles } else { shape.cols };
                let destination = if tiles > 1 && !extrema { err } else { z };
                let mut args = [
                    arg!(a),
                    arg!(b),
                    arg!(destination),
                    if vectors {
                        arg!(vector_host)
                    } else {
                        arg!(err)
                    },
                    arg!(shape.n),
                    arg!(shape.y),
                    arg!(shape.rows),
                    arg!(shape.inner),
                    arg!(columns),
                    arg!(op),
                    arg!(*axes),
                    arg!(indices),
                    arg!(row_width),
                ];
                let count = if plan.op == Op::Cartesian {
                    shape.rows
                } else if plan.op == Op::Normalize {
                    shape.n / shape.inner
                } else {
                    shape.n
                };
                check(dr::cuLaunchKernel(
                    function,
                    if vectors {
                        // Two warps per block spread short rows across SMs.
                        count.div_ceil(64)
                    } else if tiled {
                        // One block per output tile. The number of tiles
                        // cannot exceed the validated number of entries.
                        shape.rows.div_ceil(32) * shape.cols.div_ceil(64) * plan.batches as u32
                    } else if transposed {
                        shape.rows.div_ceil(32) * shape.inner.div_ceil(32) * plan.batches as u32
                    } else if tree || (plan.op == Op::Determinant && shape.inner >= 3) {
                        count * tiles
                    } else {
                        count.div_ceil(256)
                    },
                    1,
                    1,
                    if vectors { 64 } else { 256 },
                    1,
                    1,
                    0,
                    self.stream,
                    args.as_mut_ptr(),
                    null_mut(),
                ))?;
                if tiles > 1 {
                    // Exactly one block per output reduces the partials.
                    // The first launch is ordered before this one on the
                    // private stream. Extrema read winning indices from
                    // scratch and the corresponding original components.
                    let combine = match reduction {
                        Op::Min | Op::Max => 300 + reduction as u32,
                        Op::ReduceProduct => 100 + Op::ReduceProduct as u32,
                        _ => 100 + Op::Sum as u32,
                    };
                    let one = 1u32;
                    if !extrema {
                        args[0] = arg!(err);
                        args[2] = arg!(z);
                        args[7] = arg!(tiles);
                        args[8] = arg!(one);
                        // The partials are dense [group, tile], independent
                        // of the input axes used in the first launch.
                        args[10] = arg!(LINEAR);
                    }
                    args[9] = arg!(combine);
                    check(dr::cuLaunchKernel(
                        function,
                        count,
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
            }
            // No arithmetic status word is needed for these products.
            // A mapped destination was already supplied to the kernel.
            // Otherwise queue pinned array readback before the one host
            // wait. Pending drains the stream on every early exit.
            let mut pinned = host_output.is_some();
            if (use_blas || vectors)
                && !pinned
                && !dot
                && !single_norm
                && let Some(block) = output.pinned_block()
            {
                pinned = block.enqueue(self, z)?;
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
            // Both destinations have exactly output_bytes of space. Only
            // publish initialized data after the stream and status checks.
            if pinned {
                output.finish_pinned();
            } else {
                output.receive(z)?;
            }
        }
        // Elimination writes to the input workspace, so its original
        // generation cannot be reused by a subsequent operation.
        if plan.op != Op::Determinant || shape.inner < 3 {
            self.dense.publish(layout, result);
        }
        Ok(Some((use_blas || fourier, upload)))
    }
}
