//! The adapter is the only layer allowed to expose uninitialized capacity
//! to the driver. No slice of initialized bytes aliases that capacity.
use super::{Failure, Result, check, dr};
use zerocopy::FromBytes;
mod pinned;
pub use pinned::{HostBlock, Pinned, Target};

/// Accept preinitialized bytes or an empty allocation plus an element count.
/// The private supertrait prevents foreign implementations from changing the
/// transfer size after the device interval has been chosen.
pub trait Destination: sealed::Write {}
impl Destination for &mut [u8] {}
impl<T: FromBytes + Copy> Destination for (&mut Vec<T>, usize) {}

mod sealed {
    use super::*;
    pub trait Write {
        fn byte_len(&self) -> Result<usize>;
        /// Only an empty pinned destination can receive a stream-ordered write.
        fn pinned_block(&mut self) -> Option<&mut HostBlock> {
            None
        }
        /// # Safety
        /// The device has initialized the entire block returned by
        /// `pinned_block` and its stream has synchronized successfully.
        unsafe fn finish_pinned(&mut self) {
            unreachable!()
        }
        /// # Safety
        /// The source must be a synchronized, readable device interval
        /// containing at least the previously validated number of bytes.
        unsafe fn receive(&mut self, src: dr::CUdeviceptr) -> Result<()>;
    }

    impl Write for &mut [u8] {
        fn byte_len(&self) -> Result<usize> {
            Ok(self.len())
        }
        unsafe fn receive(&mut self, src: dr::CUdeviceptr) -> Result<()> {
            // SAFETY: the slice is exclusively borrowed for the synchronous transfer.
            unsafe {
                check(dr::cuMemcpyDtoH_v2(
                    self.as_mut_ptr().cast(),
                    src,
                    self.len(),
                ))
            }
        }
    }
    impl<T: FromBytes + Copy> Write for (&mut Vec<T>, usize) {
        fn byte_len(&self) -> Result<usize> {
            if !self.0.is_empty() || size_of::<T>() == 0 {
                return Err(Failure::Invalid);
            }
            if self.1 > self.0.capacity() {
                return Err(Failure::Capacity);
            }
            self.1.checked_mul(size_of::<T>()).ok_or(Failure::Capacity)
        }
        unsafe fn receive(&mut self, src: dr::CUdeviceptr) -> Result<()> {
            let bytes = self.byte_len()?;
            // SAFETY: capacity is checked in elements. The vector is exclusively
            // borrowed, empty and stable until this synchronous copy finishes.
            // Only a successful transfer initializes all requested bytes.
            // FromBytes accepts every bit pattern. On error the length stays zero.
            unsafe {
                check(dr::cuMemcpyDtoH_v2(self.0.as_mut_ptr().cast(), src, bytes))?;
                self.0.set_len(self.1);
            }
            Ok(())
        }
    }
}

#[cfg(test)]
mod probe;

#[cfg(test)]
mod tests {
    use super::{Failure, sealed::Write};
    #[test]
    fn preflight_validates_elements_before_any_driver_call() {
        let mut v = Vec::<f64>::with_capacity(7);
        let capacity = v.capacity();
        assert_eq!((&mut v, 5).byte_len().unwrap(), 40);
        assert!(matches!(
            (&mut v, capacity + 1).byte_len(),
            Err(Failure::Capacity)
        ));
        assert!(v.is_empty());
        v.push(7.0);
        assert!(matches!((&mut v, 1).byte_len(), Err(Failure::Invalid)));
        assert_eq!(v, [7.0]);
    }
}
