//! Aggregate CPU admission. A serial caller counts as one numerical worker.
//! Wider dispatch uses a private shared Rayon pool only when all permits are
//! available, so callers never wait on each other while holding a partial team.
use crate::{Error, Result, policy::Quota};
use std::{
    cell::Cell,
    sync::{Condvar, Mutex},
};

#[derive(Debug)]
pub(crate) struct Workers {
    pool: rayon::ThreadPool,
    pub(crate) saturates_host: bool,
    free: Mutex<usize>,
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
        *self.owner.free.lock().unwrap() += self.amount;
        self.owner.available.notify_all();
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
            free: Mutex::new(n),
            available: Condvar::new(),
        })
    }
    pub(crate) fn count(&self) -> usize {
        self.pool.current_num_threads()
    }
    pub(crate) fn enter(&self) -> Option<Permit<'_>> {
        if ACTIVE.get() || self.pool.current_thread_index().is_some() {
            return None;
        }
        let mut free = self.free.lock().unwrap();
        while *free == 0 {
            free = self.available.wait(free).unwrap();
        }
        *free -= 1;
        ACTIVE.set(true);
        Some(Permit {
            owner: self,
            amount: 1,
            outer: true,
        })
    }
    pub(crate) fn parallel(&self, work: impl FnOnce() -> Result<()> + Send) -> Option<Result<()>> {
        let mut free = self.free.lock().unwrap();
        let amount = self.count() - usize::from(ACTIVE.get());
        if *free < amount {
            return None;
        }
        *free -= amount;
        drop(free);
        let _team = Permit {
            owner: self,
            amount,
            outer: false,
        };
        Some(self.pool.install(work))
    }
}
