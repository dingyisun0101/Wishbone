//! Heap payload accounting. Only scratch space with an independent release can justify waiting.
#[cfg(feature = "cuda")]
mod pinned;
use crate::{Category, Error, Reason, Result, Runtime};
use std::{
    cell::Cell,
    ops::{Deref, DerefMut},
    sync::{Arc, Condvar, Mutex, Weak},
    time::{Duration, Instant},
};

#[derive(Debug)]
struct State {
    limit: usize,
    live: usize,
    workspace: usize,
    peak: usize,
    reclaimable: Vec<Weak<dyn Reclaim>>,
    // Two slots allow two independent outputs to outlive the same step.
    // Retired vectors remain charged until reused or released under pressure.
    spare: [Option<Spare>; 2],
    #[cfg(feature = "cuda")]
    pages: pinned::Pool,
}
#[derive(Debug)]
pub(crate) struct Budget {
    pub(crate) reservation: Option<Arc<crate::runtime::scope::Reservation>>,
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

#[derive(Debug)]
struct Spare {
    bytes: usize,
    data: Box<dyn std::any::Any + Send>,
}
impl State {
    fn release_spare(&mut self) {
        for slot in &mut self.spare {
            if let Some(spare) = slot.take() {
                self.workspace -= spare.bytes;
            }
        }
    }
}

impl Budget {
    pub(crate) fn new(limit: usize) -> Self {
        Self {
            state: Mutex::new(State {
                limit,
                live: 0,
                workspace: 0,
                peak: 0,
                reclaimable: Vec::new(),
                spare: [None, None],
                #[cfg(feature = "cuda")]
                pages: Default::default(),
            }),
            changed: Condvar::new(),
            reservation: None,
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
        #[cfg(feature = "cuda")]
        if s.live <= limit && limit < s.limit {
            s.release_pages();
        }
        if s.live + s.workspace > limit {
            s.release_spare();
        }
        if s.live <= limit && s.live + s.workspace > limit && !s.reclaimable.is_empty() {
            let potential = limit - s.live;
            let pending = std::mem::take(&mut s.reclaimable);
            drop(s);
            reclaim(pending, potential);
            s = self.state.lock().unwrap();
        }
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
    // Optional SIMD padding and results built under borrowed workspace must
    // never wait for other work or evict a plan currently held by the caller.
    fn try_live(self: &Arc<Self>, bytes: usize) -> Option<Claim> {
        let mut s = self.state.lock().unwrap();
        if bytes > s.limit - s.live - s.workspace {
            return None;
        }
        s.live += bytes;
        s.peak = s.peak.max(s.live + s.workspace);
        RESERVED.set(RESERVED.get() + bytes as u128);
        Some(Claim {
            budget: self.clone(),
            bytes,
            role: Role::Live,
        })
    }
    pub(crate) fn claim(self: &Arc<Self>, bytes: usize, temporary: bool) -> Result<Claim> {
        let mut s = self.state.lock().unwrap();
        loop {
            if bytes > s.limit - s.live {
                return Err(Error::capacity("reserve"));
            }
            if bytes <= s.limit - s.live - s.workspace {
                break;
            }
            if s.spare[0].is_some() {
                s.release_spare();
                continue;
            }
            #[cfg(feature = "cuda")]
            {
                s.release_pages();
                if bytes <= s.limit - s.live - s.workspace {
                    break;
                }
            }
            if !s.reclaimable.is_empty() {
                let potential = s.limit - s.live;
                let pending = std::mem::take(&mut s.reclaimable);
                drop(s);
                reclaim(pending, potential);
                s = self.state.lock().unwrap();
                continue;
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
            budget: self.clone(),
            bytes,
            role: if temporary {
                Role::Workspace
            } else {
                Role::Live
            },
        })
    }
}

/// Weak registrations allow memory pressure to discard idle plans without
/// keeping a numerical owner alive. Dropping a reservation takes the budget
/// lock, so reclaim must run outside that lock.
trait Reclaim: Send + Sync {
    fn evict(&self, potential: usize);
}
fn reclaim(pending: Vec<Weak<dyn Reclaim>>, potential: usize) {
    for entry in pending {
        if let Some(slot) = entry.upgrade() {
            slot.evict(potential);
        }
    }
}

#[derive(Debug)]
pub(crate) struct Cached<T> {
    pub(crate) data: T,
    _claim: Claim,
}

#[derive(Debug)]
pub(crate) struct PlanSlot<T>(Mutex<SlotState<T>>);
#[derive(Debug)]
struct SlotState<T> {
    plan: Option<Arc<Cached<T>>>,
    // Avoid rebuilding an evicted plan every step under unchanged pressure.
    resume_above: usize,
}

impl<T: Send + Sync> Reclaim for PlanSlot<T> {
    fn evict(&self, potential: usize) {
        let mut slot = self.0.lock().unwrap();
        slot.plan.take();
        slot.resume_above = potential;
    }
}
impl<T: Send + Sync + 'static> PlanSlot<T> {
    pub(crate) fn empty() -> Arc<Self> {
        Arc::new(Self(Mutex::new(SlotState {
            plan: None,
            resume_above: 0,
        })))
    }
    pub(crate) fn current(&self) -> Option<Arc<Cached<T>>> {
        self.0.lock().unwrap().plan.clone()
    }
    /// Build and use a plan without requesting any other reservations,
    /// invoking application code or taking the runtime configuration lock.
    /// The last active kernel releases its claim after eviction.
    pub(crate) fn prepare(
        self: &Arc<Self>,
        budget: &Arc<Budget>,
        bytes: usize,
        headroom: usize,
        build: impl FnOnce() -> Option<T>,
    ) -> Option<Arc<Cached<T>>> {
        let mut slot = self.0.lock().unwrap();
        if let Some(plan) = &slot.plan {
            return Some(plan.clone());
        }
        let mut s = budget.state.lock().unwrap();
        let footprint = crate::runtime::planning::Footprint {
            retained: bytes,
            scratch: 0,
            output: headroom,
        };
        if s.limit - s.live <= slot.resume_above || !footprint.fits(s.limit - s.live - s.workspace)
        {
            return None;
        }
        let entry = Arc::downgrade(self) as Weak<dyn Reclaim>;
        s.reclaimable
            .retain(|other| other.strong_count() != 0 && !entry.ptr_eq(other));
        s.reclaimable.push(entry);
        s.workspace += bytes;
        s.peak = s.peak.max(s.live + s.workspace);
        RESERVED.set(RESERVED.get() + bytes as u128);
        drop(s);
        let claim = Claim {
            budget: budget.clone(),
            bytes,
            role: Role::Workspace,
        };
        let plan = Arc::new(Cached {
            data: build()?,
            _claim: claim,
        });
        slot.plan = Some(plan.clone());
        Some(plan)
    }
}

#[derive(Debug, PartialEq, Eq)]
enum Role {
    Live,
    Workspace,
    // Charged as live until the final owner (possibly a snapshot) drops.
    Reusable,
}

/// Held by the allocation itself, so a snapshot and a live owner count shared bytes once.
#[derive(Debug)]
pub(crate) struct Claim {
    budget: Arc<Budget>,
    bytes: usize,
    role: Role,
}
impl Claim {
    pub(crate) fn workspace<V>(len: usize) -> Result<Self> {
        let bytes = len
            .checked_mul(size_of::<V>())
            .ok_or_else(|| Error::capacity("workspace"))?;
        Runtime::active()?.budget.claim(bytes, true)
    }
}
impl Drop for Claim {
    fn drop(&mut self) {
        if self.bytes == 0 {
            return;
        }
        let mut s = self.budget.state.lock().unwrap();
        if self.role == Role::Workspace {
            s.workspace -= self.bytes
        } else {
            s.live -= self.bytes
        }
        self.budget.changed.notify_all();
    }
}

#[derive(Debug)]
enum Payload<T> {
    Vector {
        data: Vec<T>,
        _claim: Claim,
    },
    #[cfg(feature = "cuda")]
    Locked(Box<pinned::Loan<T>>),
}
/// A live charge acquired before building a payload of known maximum length.
/// All writers bound their appends by the initial capacity. Failed builders
/// release the charge along with the partial vector.
pub(crate) struct Draft<T: Send + 'static> {
    data: Vec<T>,
    claim: Claim,
}
impl<T: Send + 'static> Draft<T> {
    pub(crate) fn new(n: usize) -> Result<Self> {
        let claim = Allocation::<T>::reserve(n)?;
        let data = crate::storage::buffer(n)?;
        Ok(Self { data, claim })
    }
    pub(crate) fn finish(self) -> Result<Allocation<T>> {
        Allocation::commit(self.data, self.claim)
    }
}
impl<T: Send + 'static> Deref for Draft<T> {
    type Target = Vec<T>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}
impl<T: Send + 'static> DerefMut for Draft<T> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        &mut self.data
    }
}
/// A numerical vector with fixed capacity until explicitly replaced.
#[derive(Debug)]
pub(crate) struct Allocation<T: Send + 'static> {
    data: Payload<T>,
    // A complete dense operand can participate in many sparse products.
    finite: std::sync::OnceLock<bool>,
    #[cfg(feature = "cuda")]
    generation: std::sync::OnceLock<std::sync::Arc<()>>,
    #[cfg(feature = "cuda")]
    copied: Option<Box<wishbone_cuda::Copied>>,
}
impl<T: Send + 'static> Drop for Allocation<T> {
    fn drop(&mut self) {
        let (data, claim) = match &mut self.data {
            Payload::Vector { data, _claim }
                if _claim.role == Role::Reusable && !data.is_empty() =>
            {
                (std::mem::take(data), _claim)
            }
            _ => return,
        };
        let mut s = claim.budget.state.lock().unwrap();
        if let Some(old) = s.spare[1].take() {
            s.workspace -= old.bytes;
        }
        s.spare[1] = s.spare[0].take();
        let bytes = std::mem::take(&mut claim.bytes);
        s.live -= bytes;
        s.workspace += bytes;
        s.spare[0] = Some(Spare {
            data: Box::new(data),
            bytes,
        });
        // A waiting caller may reclaim this vector immediately. The
        // disarmed claim has no remaining charge and needs no second lock.
        claim.budget.changed.notify_all();
    }
}
impl<T: Send + 'static> Allocation<T> {
    fn reserve(n: usize) -> Result<Claim> {
        let bytes = n
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity("allocate"))?;
        Runtime::active()?.budget.claim(bytes, false)
    }
    fn commit(data: Vec<T>, mut claim: Claim) -> Result<Self> {
        let bytes = data
            .capacity()
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity("allocate"))?;
        if bytes > claim.bytes {
            return Err(Error::capacity("unexpected allocation capacity"));
        }
        // The kernel can fall back to an unpadded result.
        if bytes < claim.bytes {
            let mut state = claim.budget.state.lock().unwrap();
            state.live -= claim.bytes - bytes;
            claim.bytes = bytes;
            claim.budget.changed.notify_all();
        }
        Ok(Self::new(Payload::Vector {
            data,
            _claim: claim,
        }))
    }
    pub(crate) fn build(n: usize, make: impl FnOnce() -> Result<Vec<T>>) -> Result<Self> {
        let claim = Self::reserve(n)?;
        Self::commit(make()?, claim)
    }
    /// A kernel holding a cached plan must be able to decline a result
    /// reservation without waiting for that same plan to be evicted.
    pub(crate) fn try_build(
        n: usize,
        make: impl FnOnce() -> Result<Option<Vec<T>>>,
    ) -> Result<Option<Self>> {
        let bytes = n
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity("allocate"))?;
        let Some(claim) = Runtime::active()?.budget.try_live(bytes) else {
            return Ok(None);
        };
        make()?.map(|data| Self::commit(data, claim)).transpose()
    }
    /// Reserve the longest possible SIMD tail without denying an exact fit.
    /// All supported group widths divide `lanes`. If padding cannot be
    /// admitted, the builder must produce exactly n entries without padding.
    pub(crate) fn grouped(
        n: usize,
        lanes: usize,
        make: impl FnOnce(bool) -> Result<Vec<T>>,
    ) -> Result<Self> {
        if n >= lanes
            && !n.is_multiple_of(lanes)
            && let Some(bytes) = n
                .checked_next_multiple_of(lanes)
                .and_then(|count| count.checked_mul(size_of::<T>()))
            && let Some(claim) = Runtime::active()?.budget.try_live(bytes)
        {
            return Self::commit(make(true)?, claim);
        }
        Self::build(n, || make(n.is_multiple_of(lanes)))
    }
    pub(crate) fn copy(data: &[T]) -> Result<Self>
    where
        T: Copy,
    {
        let mut v = Draft::new(data.len())?;
        v.extend_from_slice(data);
        v.finish()
    }
    pub(crate) fn filled(n: usize, value: T) -> Result<Self>
    where
        T: Clone,
    {
        let mut v = Draft::new(n)?;
        v.resize(n, value);
        v.finish()
    }
    // Adoption of an existing allocation, e.g. user-supplied Values.
    pub(crate) fn from_vec(data: Vec<T>) -> Result<Self> {
        let claim = Self::reserve(data.capacity())?;
        Self::commit(data, claim)
    }
    fn new(data: Payload<T>) -> Self {
        Self {
            data,
            finite: Default::default(),
            #[cfg(feature = "cuda")]
            generation: Default::default(),
            #[cfg(feature = "cuda")]
            copied: None,
        }
    }
    // A mirror identifies exactly one immutable generation. The device may
    // retain this token after the host allocation has been released or reused.
    #[cfg(feature = "cuda")]
    pub(crate) fn generation(&self) -> std::sync::Arc<()> {
        self.generation
            .get_or_init(|| std::sync::Arc::new(()))
            .clone()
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
        match &self.data {
            Payload::Vector { data, .. } => data.capacity(),
            #[cfg(feature = "cuda")]
            Payload::Locked(loan) => loan.values().len(),
        }
    }
    // Only the canonical sparse exception list supports insertion and removal.
    fn exceptions(&mut self) -> &mut Vec<T> {
        match &mut self.data {
            Payload::Vector { data, .. } => data,
            #[cfg(feature = "cuda")]
            Payload::Locked(_) => unreachable!("fixed-length result"),
        }
    }
    pub(crate) fn remove(&mut self, k: usize) {
        self.invalidate();
        self.exceptions().remove(k);
    }
    pub(crate) fn insert(&mut self, k: usize, value: T) -> Result<()>
    where
        T: Copy,
    {
        if self.len() == self.capacity() {
            let mut next = Draft::new(self.len() + 1)?;
            next.extend_from_slice(self);
            next.insert(k, value);
            *self = next.finish()?;
        } else {
            self.invalidate();
            self.exceptions().insert(k, value);
        }
        Ok(())
    }
}
impl<D: crate::Domain, T: crate::DType> Allocation<crate::Scalar<D, T>> {
    /// Scratch output is completely overwritten before publication. A reused
    /// vector starts with fresh generation and finiteness metadata.
    pub(crate) fn take_spare(n: usize) -> Result<Option<Self>> {
        let budget = &Runtime::active()?.budget;
        let mut s = budget.state.lock().unwrap();
        let Some(i) = s.spare.iter().position(|slot| {
            slot.as_ref()
                .and_then(|p| p.data.downcast_ref::<Vec<crate::Scalar<D, T>>>())
                .is_some_and(|v| v.len() == n)
        }) else {
            return Ok(None);
        };
        let Spare { bytes, data } = s.spare[i].take().unwrap();
        if i == 0 {
            s.spare[0] = s.spare[1].take();
        }
        s.workspace -= bytes;
        s.live += bytes;
        Ok(Some(Self::new(Payload::Vector {
            data: *data.downcast().unwrap(),
            _claim: Claim {
                budget: budget.clone(),
                bytes,
                role: Role::Live,
            },
        })))
    }
    pub(crate) fn output(n: usize) -> Result<Self> {
        if let Some(allocation) = Self::take_spare(n)? {
            return Ok(allocation);
        }
        let budget = &Runtime::active()?.budget;
        let bytes = n
            .checked_mul(size_of::<crate::Scalar<D, T>>())
            .ok_or_else(|| Error::capacity("allocate"))?;
        let claim = budget.claim(bytes, false)?;
        let mut data = crate::storage::buffer(n)?;
        data.resize(n, crate::Scalar::zero());
        Ok(Self::new(Payload::Vector {
            data,
            _claim: claim,
        }))
    }
    pub(crate) fn reusable(n: usize) -> Result<Self> {
        let mut allocation = Self::output(n)?;
        allocation.mark_reusable();
        Ok(allocation)
    }
    pub(crate) fn retire(mut self) {
        self.mark_reusable();
    }
    pub(crate) fn mark_reusable(&mut self) {
        match &mut self.data {
            Payload::Vector { _claim, .. } => _claim.role = Role::Reusable,
            #[cfg(feature = "cuda")]
            Payload::Locked(_) => {}
        }
    }
    /// Check all components of this allocation. Any writable access
    /// invalidates both positive and negative answers.
    pub(crate) fn all_finite(&self) -> bool {
        *self
            .finite
            .get_or_init(|| self.iter().fold(true, |ok, x| ok & x.finite()))
    }
}
impl<T: Send + 'static> Deref for Allocation<T> {
    type Target = [T];
    fn deref(&self) -> &[T] {
        match &self.data {
            Payload::Vector { data, .. } => data,
            #[cfg(feature = "cuda")]
            Payload::Locked(loan) => loan.values(),
        }
    }
}
impl<T: Send + 'static> DerefMut for Allocation<T> {
    fn deref_mut(&mut self) -> &mut [T] {
        self.invalidate();
        match &mut self.data {
            Payload::Vector { data, .. } => data,
            #[cfg(feature = "cuda")]
            Payload::Locked(loan) => loan.values_mut(),
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn reclaim_idle_indices_and_wait_only_for_active_readers() {
        let budget = Arc::new(Budget::new(24));
        let slot = PlanSlot::empty();
        assert!(slot.prepare(&budget, 20, 8, || Some(1)).is_none());
        let active = slot.prepare(&budget, 16, 8, || Some(2)).unwrap();
        assert_eq!(budget.usage(), (16, 16));
        let hit = slot
            .prepare(&budget, 16, 8, || panic!("must reuse"))
            .unwrap();
        assert!(Arc::ptr_eq(&hit, &active));
        drop(hit);
        let shared = budget.clone();
        let pending = std::thread::spawn(move || shared.claim(24, false));
        let started = Instant::now();
        while slot.0.lock().unwrap().plan.is_some() {
            assert!(started.elapsed() < Duration::from_secs(10));
            std::thread::yield_now();
        }
        assert_eq!(active.data, 2);
        assert_eq!(budget.usage().0, 16);
        drop(active);
        let full = pending.join().unwrap().unwrap();
        assert_eq!(budget.usage(), (24, 24));
        drop(full);
        assert!(slot.prepare(&budget, 16, 0, || Some(3)).is_none());
        budget.configure(25).unwrap();
        drop(slot.prepare(&budget, 16, 0, || Some(3)).unwrap());
        let reservation = budget.claim(18, false).unwrap();
        assert_eq!(budget.usage().0, 18);
        drop(reservation);
        assert_eq!(budget.usage().0, 0);
    }
    #[test]
    fn live_allocations_fail_and_independent_work_releases_capacity() {
        let pool = Arc::new(Budget::new(16));
        let live = pool.claim(8, false).unwrap();
        assert!(pool.claim(9, false).is_err());
        let temp = pool.claim(8, true).unwrap();
        let shared = pool.clone();
        let blocked = std::thread::spawn(move || shared.claim(8, false));
        drop(temp);
        let second = blocked.join().unwrap().unwrap();
        assert_eq!(pool.usage(), (16, 16));
        drop((live, second));
        assert_eq!(pool.usage(), (0, 16));
    }
}
