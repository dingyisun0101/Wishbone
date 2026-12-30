//! Heap payload accounting. Only scratch space with an independent release can justify waiting.
use crate::{Category, Error, Reason, Result, Runtime};
use std::{
    cell::Cell,
    ops::{Deref, DerefMut},
    sync::{Condvar, Mutex},
    time::{Duration, Instant},
};

#[derive(Debug)]
struct State {
    limit: usize,
    live: usize,
    workspace: usize,
    peak: usize,
}
#[derive(Debug)]
pub(crate) struct Budget {
    state: Mutex<State>,
    changed: Condvar,
}
thread_local! {
    static WAITED:Cell<Duration>=const{Cell::new(Duration::ZERO)};
    static RESERVED:Cell<u128>=const{Cell::new(0)};
}
pub(crate) fn counters() -> (Duration, u128) {
    (WAITED.get(), RESERVED.get())
}

impl Budget {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            state: Mutex::new(State {
                limit,
                live: 0,
                workspace: 0,
                peak: 0,
            }),
            changed: Condvar::new(),
        }
    }
    pub(crate) fn available(&self) -> usize {
        let s = self.state.lock().unwrap();
        s.limit - s.live - s.workspace
    }
    pub(crate) fn usage(&self) -> (usize, usize) {
        let s = self.state.lock().unwrap();
        (s.live + s.workspace, s.peak)
    }
    pub(crate) fn configure(&self, limit: usize) -> Result<()> {
        let mut s = self.state.lock().unwrap();
        if s.live + s.workspace > limit {
            return Err(Error::new(
                "configure",
                Category::Resources,
                Reason::Capacity,
                "memory budget is below current reservations",
            ));
        }
        s.limit = limit;
        self.changed.notify_all();
        Ok(())
    }
    fn claim(&'static self, bytes: usize, temporary: bool) -> Result<Claim> {
        let mut s = self.state.lock().unwrap();
        loop {
            if bytes > s.limit - s.live {
                return Err(Error::capacity("reserve"));
            }
            if bytes <= s.limit - s.live - s.workspace {
                break;
            }
            // Temporary owners run only local kernels with no new reservations or external callbacks.
            let start = Instant::now();
            s = self.changed.wait(s).unwrap();
            WAITED.set(WAITED.get() + start.elapsed());
        }
        if temporary {
            s.workspace += bytes
        } else {
            s.live += bytes
        }
        s.peak = s.peak.max(s.live + s.workspace);
        RESERVED.set(RESERVED.get() + bytes as u128);
        Ok(Claim {
            budget: self,
            bytes,
            temporary,
        })
    }
}

/// Held by the allocation itself, so a snapshot and a live owner count shared bytes once.
#[derive(Debug)]
pub(crate) struct Claim {
    budget: &'static Budget,
    bytes: usize,
    temporary: bool,
}
impl Claim {
    pub(crate) fn workspace<V>(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(size_of::<V>())
            .ok_or_else(|| Error::capacity("workspace"))?;
        Runtime::current()?.budget.claim(bytes, true)
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        let mut s = self.budget.state.lock().unwrap();
        if self.temporary {
            s.workspace -= self.bytes
        } else {
            s.live -= self.bytes
        }
        self.budget.changed.notify_all();
    }
}

/// A numerical vector with fixed capacity until explicitly replaced.
#[derive(Debug)]
pub(crate) struct Allocation<T> {
    data: Vec<T>,
    // A complete dense operand can participate in many sparse products.
    finite: std::sync::OnceLock<bool>,
    #[cfg(feature = "cuda")]
    generation: std::sync::OnceLock<std::sync::Arc<()>>,
    #[cfg(feature = "cuda")]
    copied: Option<Box<wishbone_cuda::Copied>>,
    _claim: Claim,
}
impl<T> Allocation<T> {
    pub(crate) fn from_vec(data: Vec<T>) -> Result<Self> {
        let bytes = data
            .capacity()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity("allocate"))?;
        let claim = Runtime::current()?.budget.claim(bytes, false)?;
        Ok(Self {
            data,
            finite: Default::default(),
            #[cfg(feature = "cuda")]
            generation: Default::default(),
            #[cfg(feature = "cuda")]
            copied: None,
            _claim: claim,
        })
    }
    // A mirror identifies exactly one immutable generation. The device may
    // retain this token after the host allocation has been released or reused.
    #[cfg(feature = "cuda")]
    pub(crate) fn generation(&self) -> std::sync::Arc<()> {
        self.generation
            .get_or_init(|| std::sync::Arc::new(()))
            .clone()
    }
    /// Bind a newly created host allocation to the exact bytes returned by
    /// the device. This token is cleared on the first writable access.
    #[cfg(feature = "cuda")]
    pub(crate) fn from_device(data: Vec<T>, generation: std::sync::Arc<()>) -> Result<Self> {
        let mut allocation = Self::from_vec(data)?;
        allocation.generation = std::sync::OnceLock::from(generation);
        Ok(allocation)
    }
    // Keep just the last direct assignment. Neither the source allocation
    // nor a chain of earlier copies is retained by the destination.
    #[cfg(feature = "cuda")]
    pub(crate) fn remember_copy(
        &mut self,
        dest: std::ops::Range<usize>,
        source: &Self,
        origin: usize,
    ) {
        if dest.len() * size_of::<T>() >= 4096
            && let Some(generation) = source.generation.get()
        {
            self.copied = Some(Box::new(wishbone_cuda::Copied {
                generation: generation.clone(),
                origin,
                start: dest.start,
                len: dest.len(),
            }));
        }
    }
    #[cfg(feature = "cuda")]
    pub(crate) fn copied(&self, window: std::ops::Range<usize>) -> Option<wishbone_cuda::Copied> {
        let copy = self.copied.as_deref()?;
        if copy.start < window.start || copy.start + copy.len > window.end {
            return None;
        }
        Some(wishbone_cuda::Copied {
            start: copy.start - window.start,
            ..copy.clone()
        })
    }
    fn invalidate(&mut self) {
        self.finite.take();
        #[cfg(feature = "cuda")]
        {
            self.generation.take();
            self.copied.take();
        }
    }
    pub(crate) fn capacity(&self) -> usize {
        self.data.capacity()
    }
    pub(crate) fn remove(&mut self, k: usize) {
        self.invalidate();
        self.data.remove(k);
    }
    pub(crate) fn insert(&mut self, k: usize, value: T) -> Result<()>
    where
        T: Copy,
    {
        if self.data.len() == self.capacity() {
            let mut next = crate::storage::buffer(self.data.len() + 1)?;
            next.extend_from_slice(&self.data);
            next.insert(k, value);
            *self = Self::from_vec(next)?;
        } else {
            self.invalidate();
            self.data.insert(k, value);
        }
        Ok(())
    }
}
impl<D: crate::Domain, T: crate::DType> Allocation<crate::Scalar<D, T>> {
    /// Check all components of this allocation. Any writable access
    /// invalidates both positive and negative answers.
    pub(crate) fn all_finite(&self) -> bool {
        *self
            .finite
            .get_or_init(|| self.iter().fold(true, |ok, x| ok & x.finite()))
    }
}
impl<T> Deref for Allocation<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        &self.data
    }
}
impl<T> DerefMut for Allocation<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.invalidate();
        &mut self.data
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn live_allocations_fail_and_independent_work_releases_capacity() {
        let pool = Box::leak(Box::new(Budget::new(16)));
        let live = pool.claim(8, false).unwrap();
        assert!(pool.claim(9, false).is_err());
        let temp = pool.claim(8, true).unwrap();
        let shared: &'static Budget = pool;
        let blocked = std::thread::spawn(move || shared.claim(8, false));
        drop(temp);
        let second = blocked.join().unwrap().unwrap();
        assert_eq!(pool.usage(), (16, 16));
        drop((live, second));
        assert_eq!(pool.usage(), (0, 16));
    }
}
