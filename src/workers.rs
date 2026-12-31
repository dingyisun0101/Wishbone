//! Aggregate CPU admission. A serial caller counts as one numerical worker.
//! Wider dispatch uses a private shared Rayon pool only when all permits are
//! available, so callers never wait on each other while holding a partial team.
use crate::{Error, Result, policy::Quota};
use std::{
    cell::Cell,
    sync::{
        Condvar, Mutex,
        atomic::{
            AtomicUsize,
            Ordering::{Acquire, Relaxed, SeqCst},
        },
    },
};

#[derive(Debug)]
pub(crate) struct Workers {
    pool: rayon::ThreadPool,
    pub(crate) saturates_host: bool,
    free: AtomicUsize,
    waiting: AtomicUsize,
    gate: Mutex<()>,
    available: Condvar,
}

thread_local! { static ACTIVE: Cell<bool> = const {Cell::new(false)}; }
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
        self.owner.free.fetch_add(self.amount, SeqCst);
        if self.owner.waiting.load(SeqCst) != 0 {
            let _guard = self.owner.gate.lock().unwrap();
            self.owner.available.notify_all();
        }
    }
}
impl Workers {
    pub(crate) fn new(quota: Quota) -> Result<Self> {
        let available = std::thread::available_parallelism()
            .map_err(|_| Error::capacity("threads"))?
            .get();
        let n = quota.resolve(available)?;
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .thread_name(|i| format!("wishbone-{i}"))
            .build()
            .map_err(|_| Error::capacity("threads"))?;
        Ok(Self {
            pool,
            saturates_host: n == available,
            free: AtomicUsize::new(n),
            waiting: AtomicUsize::new(0),
            gate: Mutex::new(()),
            available: Condvar::new(),
        })
    }
    pub(crate) fn count(&self) -> usize {
        self.pool.current_num_threads()
    }
    fn take(&self, amount: usize, order: std::sync::atomic::Ordering) -> bool {
        self.free
            .try_update(
                if order == SeqCst { SeqCst } else { Acquire },
                order,
                |free| free.checked_sub(amount),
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
        if ACTIVE.get() || self.pool.current_thread_index().is_some() {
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
        let amount = self.count() - usize::from(ACTIVE.get());
        if !self.take(amount, Relaxed) {
            return None;
        }
        let _team = Permit {
            owner: self,
            amount,
            outer: false,
        };
        Some(self.pool.install(work))
    }
}

#[cfg(test)]
mod tests {
    use super::*;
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
