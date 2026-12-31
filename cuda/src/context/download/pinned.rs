//! CUDA-allocated page-locked host storage. A raw block has no readable
//! contents. Typed access starts only after a successful transfer or a
//! synchronized device write to a mapped scalar.
use super::super::{Context, Engine};
use super::{Destination, Failure, Result, check, dr, sealed::Write};
use std::{
    marker::PhantomData,
    ops::{Deref, DerefMut},
    ptr::NonNull,
    sync::Arc,
};
use zerocopy::{FromBytes, Immutable, IntoBytes};

#[derive(Debug)]
pub struct HostBlock {
    context: Arc<Context>,
    data: NonNull<u8>,
    mapped: Option<dr::CUdeviceptr>,
    bytes: usize,
}

// SAFETY: an untyped block is uniquely owned. No method exposes a pointer
// or permits mutation via shared access. The allocating context stays alive.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

impl Engine {
    /// Opt in to direct device writes for a host-visible scalar. The
    /// mapping belongs to this context and survives recycling of the page.
    /// Some contexts support page locking without device mapping.
    pub fn mapped_scalar(&mut self, bytes: usize) -> Result<HostBlock> {
        if !matches!(bytes, 4 | 8 | 16) {
            return Err(Failure::Invalid);
        }
        let mut block = self.pinned(bytes)?;
        let _bound = self.context.bind()?;
        let mut address = 0;
        // SAFETY: the block is live and owned by the bound CUDA context.
        let status = unsafe {
            dr::cuMemHostGetDevicePointer_v2(&mut address, block.data.as_ptr().cast(), 0)
        };
        match status {
            dr::CUresult::CUDA_SUCCESS => block.mapped = Some(address),
            dr::CUresult::CUDA_ERROR_INVALID_VALUE | dr::CUresult::CUDA_ERROR_NOT_SUPPORTED => {}
            other => check(other)?,
        }
        Ok(block)
    }

    pub fn pinned(&mut self, bytes: usize) -> Result<HostBlock> {
        if bytes == 0 || bytes > isize::MAX as usize {
            return Err(Failure::Invalid);
        }
        let _bound = self.context.bind()?;
        let mut p = std::ptr::null_mut();
        // SAFETY: the context is bound, the size checked, and ownership of
        // the successful allocation passes to exactly one HostBlock.
        unsafe {
            check(dr::cuMemAllocHost_v2(&mut p, bytes))?;
        }
        Ok(HostBlock {
            context: self.context.clone(),
            data: NonNull::new(p.cast()).ok_or(Failure::Invalid)?,
            mapped: None,
            bytes,
        })
    }
}

impl Drop for HostBlock {
    fn drop(&mut self) {
        if let Ok(_bound) = self.context.bind() {
            // SAFETY: all borrows and synchronous transfers are complete.
            unsafe {
                dr::cuMemFreeHost(self.data.as_ptr().cast());
            }
        }
    }
}

impl HostBlock {
    /// Only the allocating engine may use this address for a device write.
    pub(in crate::context) fn address(&self, engine: &Engine) -> Option<dr::CUdeviceptr> {
        self.mapped
            .filter(|_| Arc::ptr_eq(&self.context, &engine.context))
    }

    pub fn bytes(&self) -> usize {
        self.bytes
    }
    pub fn typed<T: Copy + FromBytes + IntoBytes + Immutable>(self) -> Result<Pinned<T>> {
        if size_of::<T>() == 0
            || !self.bytes.is_multiple_of(size_of::<T>())
            || !self.data.as_ptr().cast::<T>().is_aligned()
        {
            return Err(Failure::Invalid);
        }
        Ok(Pinned {
            block: self,
            len: 0,
            element: PhantomData,
        })
    }
}

#[derive(Debug)]
pub struct Pinned<T> {
    block: HostBlock,
    len: usize,
    element: PhantomData<T>,
}
impl<T> Pinned<T> {
    /// Relinquish access to all previously initialized values.
    pub fn recycle(self) -> HostBlock {
        self.block
    }
}
impl<T> Deref for Pinned<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        // SAFETY: typed construction checks alignment, divisibility and
        // FromBytes. Only a completed device write can set a nonzero length.
        unsafe { std::slice::from_raw_parts(self.block.data.as_ptr().cast(), self.len) }
    }
}
impl<T> DerefMut for Pinned<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        // SAFETY: the same range is initialized and exclusively borrowed.
        unsafe { std::slice::from_raw_parts_mut(self.block.data.as_ptr().cast(), self.len) }
    }
}

/// Support either exact pinned storage or the usual Vec destination.
pub enum Target<'a, T> {
    Regular(&'a mut Vec<T>, usize),
    Locked(&'a mut Pinned<T>),
}
impl<T: FromBytes + Copy> Destination for Target<'_, T> {}
impl<T: FromBytes + Copy> Write for Target<'_, T> {
    fn byte_len(&self) -> Result<usize> {
        match self {
            Self::Regular(v, n) if v.is_empty() && size_of::<T>() > 0 && *n <= v.capacity() => {
                n.checked_mul(size_of::<T>()).ok_or(Failure::Capacity)
            }
            Self::Locked(v) if v.len == 0 => Ok(v.block.bytes),
            _ => Err(Failure::Invalid),
        }
    }
    fn scalar_block(&mut self) -> Option<&HostBlock> {
        match self {
            Self::Locked(v) if v.len == 0 => Some(&v.block),
            _ => None,
        }
    }
    unsafe fn finish_mapped(&mut self) {
        let Self::Locked(v) = self else {
            unreachable!()
        };
        v.len = v.block.bytes / size_of::<T>();
    }
    unsafe fn receive(&mut self, src: dr::CUdeviceptr) -> Result<()> {
        let bytes = self.byte_len()?;
        // SAFETY: caller guarantees the checked source span. Host storage
        // remains exclusive until the synchronous transfer returns.
        unsafe {
            match self {
                Self::Regular(v, n) => (&mut **v, *n).receive(src),
                Self::Locked(v) => {
                    check(dr::cuMemcpyDtoH_v2(
                        v.block.data.as_ptr().cast(),
                        src,
                        bytes,
                    ))?;
                    v.len = bytes / size_of::<T>();
                    Ok(())
                }
            }
        }
    }
}
