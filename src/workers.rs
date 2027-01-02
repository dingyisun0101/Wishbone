//! Aggregate CPU admission. A serial caller counts as one numerical worker.
//! Reserve a team in one step. Nested calls share the admitted Rayon pool.
use crate::{Error, Result, policy::Quota};
use std::{
    cell::Cell,
    sync::{
        Condvar, Mutex, OnceLock,
        atomic::{
            AtomicIsize, AtomicUsize,
            Ordering::{Acquire, Relaxed, SeqCst},
        },
    },
};

// Each sweep has a barrier. Leave scheduling headroom on an eight-core
// performance cluster for the caller and other runnable tasks. A wider
// runtime can still use its full team for work with independent tiles.
pub(crate) const STREAM_THREADS: usize = 5;

#[derive(Debug)]
pub(crate) struct Workers {
    pool: rayon::ThreadPool,
    /// Reuse the weak task binding on both teams. The compact pool may
    /// start long after the managed runtime granted the original team.
    binding: Option<crate::runtime::scope::Binding>,
    compact: OnceLock<Option<rayon::ThreadPool>>,
    pub(crate) saturates_host: bool,
    // Negative free capacity represents jobs draining after a reduction.
    free: AtomicIsize,
    width: AtomicUsize,
    automatic: bool,
    resized: Mutex<Option<std::sync::Arc<rayon::ThreadPool>>>,
    change: Mutex<Option<crate::runtime::resources::PendingResize>>,
    waiting: AtomicUsize,
    gate: Mutex<()>,
    available: Condvar,
}

thread_local! {
    static ACTIVE: Cell<bool> = const {Cell::new(false)};
    // Only threads of these two private pools are already admitted.
    // A caller in an unrelated Rayon pool still needs a permit.
    static PRIVATE_WORKER: Cell<bool> = const {Cell::new(false)};
}
pub(crate) fn on_worker() -> bool {
    PRIVATE_WORKER.get()
}
pub(crate) fn admitted() -> bool {
    ACTIVE.get() || PRIVATE_WORKER.get()
}
pub(crate) struct Permit<'a> {
    owner: &'a Workers,
    amount: usize,
    outer: bool,
}
impl Drop for Permit<'_> {
    fn drop(&mut self) {
        if self.outer {
            ACTIVE.set(false)
        }
        // A waiter publishes its presence before checking free again. The
        // total order prevents both sides from missing each other. Pair
        // notification with the gate to close the check-to-sleep window.
        let amount = self.amount as isize;
        let before = self.owner.free.fetch_add(amount, SeqCst);
        if before < 0 && before + amount >= 0 {
            self.owner.finish_resize();
        }
        self.owner.wake();
    }
}
#[cfg(feature = "realtime")]
// The optional admission policy needs access to the private worker counters.
#[path = "realtime/admission.rs"]
mod realtime;

impl Workers {
    pub(crate) fn automatic() -> Result<Self> {
        let visible = std::thread::available_parallelism()
            .map_err(|_| Error::capacity("threads"))?
            .get();
        let mut workers = Self::new(Quota::Count(visible.min(rayon::current_num_threads())))?;
        workers.automatic = true;
        Ok(workers)
    }
    pub(crate) fn new(quota: Quota) -> Result<Self> {
        Self::with_binding(quota, None)
    }
    pub(crate) fn with_binding(
        quota: Quota,
        binding: Option<crate::runtime::scope::Binding>,
    ) -> Result<Self> {
        let main_binding = binding.clone();
        let available = std::thread::available_parallelism()
            .map_err(|_| Error::capacity("threads"))?
            .get();
        let n = quota.resolve(available)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("wishbone-{i}"))
            .start_handler(move |_| bind(&main_binding))
            .build()
            .map_err(|_| Error::capacity("threads"))?;
        Ok(Self {
            pool,
            binding,
            compact: OnceLock::new(),
            saturates_host: n == available,
            free: AtomicIsize::new(n as isize),
            width: AtomicUsize::new(n),
            automatic: false,
            resized: Mutex::default(),
            change: Mutex::default(),
            waiting: AtomicUsize::new(0),
            gate: Mutex::new(()),
            available: Condvar::new(),
        })
    }
    pub(crate) fn capacity(&self) -> usize {
        self.pool.current_num_threads()
    }
    pub(crate) fn limit(&self) -> usize {
        self.width.load(Acquire)
    }
    pub(crate) fn count(&self) -> usize {
        if self.automatic && rayon::current_thread_index().is_some() {
            self.limit().min(rayon::current_num_threads())
        } else {
            self.limit()
        }
    }
    fn wake(&self) {
        if self.waiting.load(SeqCst) != 0 {
            let _guard = self.gate.lock().unwrap();
            self.available.notify_all();
        }
    }
    pub(crate) fn adjust(
        &self,
        mut request: crate::runtime::resources::PendingResize,
    ) -> Result<()> {
        let mut pending = self.change.lock().unwrap();
        let old = self.limit();
        let new = request.requested();
        if new == 0 {
            return Err(request.reject(
                old,
                crate::policy::invalid("CPU allocation requires at least one worker"),
            ));
        }
        if new > self.capacity() {
            return Err(request.reject(
                old,
                Error::new(
                    "resize",
                    crate::Category::Resources,
                    crate::Reason::Capacity,
                    "requested worker count exceeds the CPU ceiling",
                ),
            ));
        }
        if pending.is_some() {
            return Err(request.reject(
                old,
                crate::policy::invalid("a previous CPU reduction is still draining"),
            ));
        }
        // Real-time admission holds the gate for the entire step. Never
        // make a real-time permit publish a resize or acquire a history lock.
        let Ok(gate) = self.gate.try_lock() else {
            return Err(request.reject(
                old,
                Error::new(
                    "resize",
                    crate::Category::Resources,
                    crate::Reason::Capacity,
                    "CPU admission is busy",
                ),
            ));
        };
        if let Err(err) = request.begin(old) {
            return Err(request.reject(old, err));
        }
        self.width.store(new, SeqCst);
        let delta = new as isize - old as isize;
        let free = self.free.fetch_add(delta, SeqCst) + delta;
        if free < 0 {
            *pending = Some(request);
        } else {
            request.complete();
        }
        drop(gate);
        if delta > 0 {
            self.wake();
        }
        Ok(())
    }
    fn finish_resize(&self) {
        let mut pending = self.change.lock().unwrap();
        if self.free.load(SeqCst) >= 0
            && let Some(request) = pending.take()
        {
            request.complete();
        }
    }
    fn take(&self, amount: usize, order: std::sync::atomic::Ordering) -> bool {
        self.free
            .try_update(
                if order == SeqCst { SeqCst } else { Acquire },
                order,
                |free| (free >= amount as isize).then_some(free - amount as isize),
            )
            .is_ok()
    }
    #[cold]
    fn wait_for_one(&self) {
        let mut guard = self.gate.lock().unwrap();
        self.waiting.fetch_add(1, SeqCst);
        while !self.take(1, SeqCst) {
            guard = self.available.wait(guard).unwrap();
        }
        self.waiting.fetch_sub(1, SeqCst);
    }
    pub(crate) fn enter(&self) -> Option<Permit<'_>> {
        if ACTIVE.get() || PRIVATE_WORKER.get() {
            return None;
        }
        if !self.take(1, Relaxed) {
            self.wait_for_one();
        }
        ACTIVE.set(true);
        Some(Permit {
            owner: self,
            amount: 1,
            outer: true,
        })
    }
    pub(crate) fn parallel(&self, work: impl FnOnce() -> Result<()> + Send) -> Option<Result<()>> {
        if PRIVATE_WORKER.get() {
            return Some(work());
        }
        self.team(false, |pool, _| pool.install(work))
    }
    pub(crate) fn team<R>(
        &self,
        compact: bool,
        work: impl FnOnce(&rayon::ThreadPool, usize) -> R,
    ) -> Option<R> {
        if PRIVATE_WORKER.get() {
            return None;
        }
        let admitted = usize::from(ACTIVE.get());
        let width = self
            .count()
            .min(self.free.load(Relaxed).max(0) as usize + admitted);
        if width == 0 || (width == 1 && admitted == 1) {
            return None;
        }
        let amount = width - admitted;
        if !self.take(amount, Relaxed) {
            return None;
        }
        let _team = Permit {
            owner: self,
            amount,
            outer: false,
        };
        // Keep at most one alternate width cached. A new pool inherits
        // the grant binding and the original team's CPU affinity.
        let resized;
        let pool = if compact && width > STREAM_THREADS {
            self.compact
                .get_or_init(|| {
                    // The first streaming request can arrive on an individually
                    // pinned thread. Create the team from the runtime pool so
                    // it inherits the CPU set admitted at setup.
                    self.pool
                        .install(|| stream_builder(self.binding.clone()).build().ok())
                })
                .as_ref()?
        } else if width == self.capacity() {
            &self.pool
        } else {
            let mut cache = self.resized.lock().unwrap();
            if cache
                .as_ref()
                .is_none_or(|p| p.current_num_threads() != width)
            {
                let binding = self.binding.clone();
                let builder = || {
                    rayon::ThreadPoolBuilder::new()
                        .num_threads(width)
                        .start_handler(move |_| bind(&binding))
                };
                *cache = Some(std::sync::Arc::new(
                    self.pool.install(|| builder().build().ok())?,
                ));
            }
            resized = cache.as_ref()?.clone();
            &resized
        };
        Some(work(pool, width))
    }
}

/// Register a pool thread with both CPU admission and the owning task.
fn bind(binding: &Option<crate::runtime::scope::Binding>) {
    PRIVATE_WORKER.set(true);
    if let Some(b) = binding {
        crate::runtime::scope::bind_worker(b.clone());
    }
}

fn stream_builder(binding: Option<crate::runtime::scope::Binding>) -> rayon::ThreadPoolBuilder {
    let pool = rayon::ThreadPoolBuilder::new()
        .num_threads(STREAM_THREADS)
        .thread_name(|i| format!("wishbone-stream-{i}"));
    #[cfg(target_os = "linux")]
    if let Some(mask) = fast_cpus() {
        return pool.start_handler(move |_| {
            bind(&binding);
            // A system may deny affinity requests. The inherited mask is
            // always a valid placement for this optional schedule.
            let _ = rustix::thread::sched_setaffinity(None, &mask);
        });
    }
    pool.start_handler(move |_| bind(&binding))
}

#[cfg(target_os = "linux")]
fn fast_cpus() -> Option<rustix::thread::CpuSet> {
    use rustix::thread::{CpuSet, sched_getaffinity};
    let inherited = sched_getaffinity(None).ok()?;
    let mut clocks = Vec::new();
    for id in (0..CpuSet::MAX_CPU).filter(|&i| inherited.is_set(i)) {
        let path = format!("/sys/devices/system/cpu/cpu{id}/cpufreq/cpuinfo_max_freq");
        clocks.push((
            id,
            std::fs::read_to_string(path)
                .ok()?
                .trim()
                .parse::<u64>()
                .ok()?,
        ));
    }
    let peak = clocks.iter().map(|&(_, f)| f).max()?;
    let mut mask = CpuSet::new();
    let mut count = 0;
    for &(id, f) in &clocks {
        if f >= peak - peak / 10 {
            count += 1;
            mask.set(id);
        }
    }
    (count > STREAM_THREADS && count < clocks.len()).then_some(mask)
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    #[cfg(target_os = "linux")]
    fn lazy_workers_inherit_the_runtime_mask_when_the_caller_is_pinned() {
        use rustix::thread::{CpuSet, sched_getaffinity, sched_setaffinity};
        let n = STREAM_THREADS + 1;
        if std::thread::available_parallelism().unwrap().get() < n {
            return;
        }
        let workers = Workers::new(Quota::Count(n)).unwrap();
        let allowed = sched_getaffinity(None).unwrap();
        let core = (0..CpuSet::MAX_CPU).find(|&i| allowed.is_set(i)).unwrap();
        let mut mask = CpuSet::new();
        mask.set(core);
        // A separate thread leaves the test runner's affinity intact.
        std::thread::spawn(move || {
            sched_setaffinity(None, &mask).unwrap();
            let _caller = workers.enter().unwrap();
            workers
                .team(true, |pool, _| {
                    pool.broadcast(|_| {
                        let worker = sched_getaffinity(None).unwrap();
                        assert!((0..CpuSet::MAX_CPU).any(|i| i != core && worker.is_set(i)));
                        assert!(
                            (0..CpuSet::MAX_CPU).all(|i| !worker.is_set(i) || allowed.is_set(i))
                        );
                    });
                })
                .unwrap();
        })
        .join()
        .unwrap();
    }

    #[test]
    fn both_teams_share_one_budget() {
        let n = std::thread::available_parallelism().unwrap().get().min(12);
        if n < 2 {
            return;
        }
        let workers = Workers::new(Quota::Count(n)).unwrap();
        for compact in [true, false, true] {
            let caller = workers.enter().unwrap();
            workers
                .team(compact, |pool, _| {
                    assert_eq!(workers.free.load(Relaxed), 0);
                    assert!(workers.team(!compact, |_, _| ()).is_none());
                    let participants = pool.broadcast(|_| workers.enter().is_none());
                    assert!(participants.iter().all(|p| *p));
                    assert_eq!(
                        participants.len(),
                        if compact { n.min(STREAM_THREADS) } else { n }
                    );
                })
                .unwrap();
            drop(caller);
            assert_eq!(workers.free.load(Relaxed), n as isize);
        }
    }

    #[test]
    fn contended_callers_release_permits_and_nested_requests_reuse_them() {
        let pool = Workers::new(Quota::Count(1)).unwrap();
        let running = AtomicUsize::new(0);
        let barrier = std::sync::Barrier::new(6);
        std::thread::scope(|scope| {
            for _ in 0..6 {
                scope.spawn(|| {
                    barrier.wait();
                    for _ in 0..500 {
                        let _permit = pool.enter().unwrap();
                        assert!(pool.enter().is_none());
                        assert_eq!(running.fetch_add(1, Relaxed), 0);
                        std::thread::yield_now();
                        assert_eq!(running.fetch_sub(1, Relaxed), 1);
                    }
                });
            }
        });
        assert_eq!(pool.free.load(Relaxed), 1);
        assert_eq!(pool.waiting.load(Relaxed), 0);
        pool.parallel(|| {
            assert!(pool.enter().is_none());
            Ok(())
        })
        .unwrap()
        .unwrap();
    }
}
