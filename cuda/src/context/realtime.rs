//! A private local-formula stream inside the engine's admitted CUDA partition.
//! A prepared step owns its module and allocation even if the engine retires.
use super::{
    Arc, Context, Engine, Failure, Formula, Pending, Plan, Precision, Result, align, check, dr,
    null_mut,
};
use std::sync::atomic::{AtomicUsize, Ordering};
use zerocopy::IntoBytes;

/// Two device generations, one encoded formula and a checked status word.
/// Only the submission worker touches this object after warmup.
pub struct ResidentLocal {
    context: Arc<Context>,
    quota: Arc<AtomicUsize>,
    bytes: usize,
    stream: dr::CUstream,
    module: dr::CUmodule,
    function: dr::CUfunction,
    base: dr::CUdeviceptr,
    state: [dr::CUdeviceptr; 2],
    code: dr::CUdeviceptr,
    status: dr::CUdeviceptr,
    width: usize,
    len: usize,
}

// SAFETY: every driver call binds the retained context and mutable access is
// exclusive. There are no host pointers or outstanding host DMA on return.
unsafe impl Send for ResidentLocal {}

impl Engine {
    /// Validate, reserve and warm a fixed local program without committing the warmup.
    pub fn prepare_local(
        &mut self,
        mut plan: Plan,
        input: &[u8],
        formula: Formula<'_>,
    ) -> Result<ResidentLocal> {
        if !matches!(plan.format.component, Precision::F32 | Precision::F64) {
            return Err(Failure::Invalid);
        }
        let code = formula.encode(plan)?;
        let code = code.as_bytes();
        let width = plan.format.width();
        plan.cols = code.len() / width;
        plan.check(input.len(), code.len(), input.len())?;
        let stride = align(input.len())?;
        let start = stride.checked_mul(2).ok_or(Failure::Capacity)?;
        let end = start
            .checked_add(align(code.len())?)
            .ok_or(Failure::Capacity)?;
        let bytes = end.checked_add(8).ok_or(Failure::Capacity)?;
        if bytes > self.workspace_limit() {
            return Err(Failure::Capacity);
        }
        let context = self.context.clone();
        // Construct the owner before binding. On an early return the guard
        // pops first, so partial cleanup may safely rebind the same context.
        let mut local = ResidentLocal {
            context: context.clone(),
            quota: self.resident.clone(),
            bytes: 0,
            stream: null_mut(),
            module: null_mut(),
            function: null_mut(),
            base: 0,
            state: [0; 2],
            code: 0,
            status: 0,
            width,
            len: plan.rows,
        };
        let _binding = context.bind()?;
        if self.allocated > self.workspace_limit() - bytes {
            self.release_workspace()?;
        }
        // SAFETY: plan.check and the checked layout above cover both fields,
        // the padded instruction interval and the aligned 64-bit error word.
        unsafe {
            check(dr::cuMemAlloc_v2(&mut local.base, bytes))?;
            local.quota.fetch_add(bytes, Ordering::AcqRel);
            local.bytes = bytes;
            local.state = [local.base, local.base + stride as u64];
            local.code = local.base + start as u64;
            local.status = local.base + end as u64;
            if context.green.is_null() {
                check(dr::cuStreamCreate(&mut local.stream, 1))?;
            } else {
                check(dr::cuGreenCtxStreamCreate(
                    &mut local.stream,
                    context.green,
                    1,
                    0,
                ))?;
            }
            (local.module, _) = Self::compile(Some(plan.format))?;
            check(dr::cuModuleGetFunction(
                &mut local.function,
                local.module,
                c"local_formula".as_ptr(),
            ))?;
            let mut pending = Pending(Some(local.stream));
            check(dr::cuMemcpyHtoDAsync_v2(
                local.code,
                code.as_ptr().cast(),
                code.len(),
                local.stream,
            ))?;
            check(dr::cuMemcpyHtoDAsync_v2(
                local.state[0],
                input.as_ptr().cast(),
                input.len(),
                local.stream,
            ))?;
            check(dr::cuStreamSynchronize(local.stream))?;
            pending.0 = None;
        }
        // A bad sample can be replaced before the first real step. Warmup
        // checks the launch itself and deliberately discards its candidate.
        local.launch()?;
        Ok(local)
    }
}

impl ResidentLocal {
    // The calling worker holds the context binding for the complete step.
    fn launch(&mut self) -> Result<u64> {
        let mut n = self.len as u32;
        let mut args = [
            std::ptr::addr_of_mut!(self.state[0]).cast(),
            std::ptr::addr_of_mut!(self.code).cast(),
            std::ptr::addr_of_mut!(self.state[1]).cast(),
            std::ptr::addr_of_mut!(self.status).cast(),
            std::ptr::addr_of_mut!(n).cast(),
        ];
        let mut status = u64::MAX;
        let mut pending = Pending(Some(self.stream));
        // SAFETY: the five arguments match local_formula in local.cu. The
        // driver copies the arguments at launch. The two arrays are disjoint,
        // and the stream is drained on every exit before resources can retire.
        unsafe {
            check(dr::cuMemsetD8Async(self.status, 255, 8, self.stream))?;
            check(dr::cuLaunchKernel(
                self.function,
                n.div_ceil(256),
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
            check(dr::cuStreamSynchronize(self.stream))?;
            pending.0 = None;
            check(dr::cuMemcpyDtoH_v2(
                std::ptr::addr_of_mut!(status).cast(),
                self.status,
                8,
            ))?;
        }
        Ok(status)
    }

    /// Stage modified components, run once and download the requested positions.
    /// All offsets count whole components. Only a fully checked result advances
    /// the current generation. A failed readback can leave partial scratch bytes.
    pub fn advance(
        &mut self,
        data: &mut [u8],
        dirty: &[u8],
        first: usize,
        observations: Option<&[usize]>,
    ) -> Result<()> {
        if data.len() != self.width * self.len || dirty.len() > self.len || first > dirty.len() {
            return Err(Failure::Invalid);
        }
        let context = self.context.clone();
        let _binding = context.bind()?;
        let mut pending = Pending(Some(self.stream));
        self.upload(data, dirty, first)?;
        let code = self.launch()?;
        pending.0 = None;
        if code != u64::MAX {
            return Err(Failure::Arithmetic {
                index: (code >> 8) as usize,
                code: (code & 255) as u32,
            });
        }
        if let Some(indices) = observations {
            // Adjacent observations share one transfer.
            let mut rest = indices;
            while let Some((&start, tail)) = rest.split_first() {
                if start >= self.len {
                    return Err(Failure::Invalid);
                }
                let mut end = start + 1;
                rest = tail;
                while end < self.len && rest.first() == Some(&end) {
                    end += 1;
                    rest = &rest[1..];
                }
                self.read(
                    1,
                    start * self.width,
                    &mut data[start * self.width..end * self.width],
                )?;
            }
        } else {
            self.read(1, 0, data)?;
        }
        self.state.swap(0, 1);
        Ok(())
    }

    fn upload(&self, data: &[u8], dirty: &[u8], first: usize) -> Result<()> {
        let mut i = first;
        while i < dirty.len() {
            if dirty[i] == 0 {
                i += 1;
                continue;
            }
            let start = i;
            while i < dirty.len() && dirty[i] != 0 {
                i += 1;
            }
            let input = &data[start * self.width..i * self.width];
            // SAFETY: the validated range lies within the current input.
            unsafe {
                check(dr::cuMemcpyHtoDAsync_v2(
                    self.state[0] + (start * self.width) as u64,
                    input.as_ptr().cast(),
                    input.len(),
                    self.stream,
                ))?;
            }
        }
        Ok(())
    }

    /// Download the last complete device state including any later input writes.
    pub fn download(&self, data: &mut [u8], dirty: &[u8], first: usize) -> Result<()> {
        if data.len() != self.width * self.len || dirty.len() > self.len || first > dirty.len() {
            return Err(Failure::Invalid);
        }
        let _binding = self.context.bind()?;
        let mut pending = Pending(Some(self.stream));
        self.upload(data, dirty, first)?;
        // SAFETY: complete any pending host reads before overwriting the slice.
        unsafe {
            check(dr::cuStreamSynchronize(self.stream))?;
        }
        pending.0 = None;
        self.read(0, 0, data)
    }

    fn read(&self, which: usize, start: usize, out: &mut [u8]) -> Result<()> {
        // SAFETY: callers bound the context, synchronized the producer and
        // checked the requested window against the fixed payload size.
        unsafe {
            check(dr::cuMemcpyDtoH_v2(
                out.as_mut_ptr().cast(),
                self.state[which] + start as u64,
                out.len(),
            ))
        }
    }
}

impl Drop for ResidentLocal {
    fn drop(&mut self) {
        if let Ok(_binding) = self.context.bind() {
            // SAFETY: this owner exclusively holds every non-null handle.
            unsafe {
                if !self.stream.is_null() {
                    dr::cuStreamSynchronize(self.stream);
                    dr::cuStreamDestroy_v2(self.stream);
                }
                if !self.module.is_null() {
                    dr::cuModuleUnload(self.module);
                }
                if self.base != 0 && dr::cuMemFree_v2(self.base) == dr::CUresult::CUDA_SUCCESS {
                    self.quota.fetch_sub(self.bytes, Ordering::AcqRel);
                }
            }
        }
    }
}
