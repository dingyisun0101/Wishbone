//! CUDA-allocated page-locked host storage. A raw block has no readable
//! contents. Typed access starts only after a complete synchronous transfer.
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
    bytes: usize,
}

// SAFETY: an untyped block is uniquely owned. No method exposes a pointer
// or permits mutation via shared access. The allocating context stays alive.
unsafe impl Send for HostBlock {}
unsafe impl Sync for HostBlock {}

impl Engine {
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
        // FromBytes. Only receive sets a nonzero length on success.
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
