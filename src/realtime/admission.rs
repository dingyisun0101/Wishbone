//! A single nonblocking attempt against the ordinary CPU quota.
use super::{Relaxed, SeqCst, Workers};
use std::sync::MutexGuard;

pub(crate) struct RealtimePermit<'a> {
    owner: &'a Workers,
    _gate: MutexGuard<'a, ()>,
}

impl Workers {
    pub(crate) fn try_realtime(&self) -> Option<RealtimePermit<'_>> {
        // Admit only when nobody is asleep. Holding the gate prevents a new
        // sleeper until release, so Drop needs neither a lock nor a wakeup.
        let gate = self.gate.try_lock().ok()?;
        if self.waiting.load(SeqCst) != 0 {
            return None;
        }
        let n = self.free.load(Relaxed);
        if n <= 0 {
            return None;
        }
        self.free.compare_exchange(n, n - 1, SeqCst, Relaxed).ok()?;
        Some(RealtimePermit {
            owner: self,
            _gate: gate,
        })
    }
}

impl Drop for RealtimePermit<'_> {
    fn drop(&mut self) {
        self.owner.free.fetch_add(1, SeqCst);
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::policy::Quota;

    #[test]
    fn admission_is_conservative_and_permits_return_to_the_shared_pool() {
        let workers = Workers::new(Quota::Count(1)).unwrap();
        let normal = workers.enter().unwrap();
        assert!(workers.try_realtime().is_none());
        drop(normal);
        let permit = workers.try_realtime().unwrap();
        assert!(workers.try_realtime().is_none());
        assert!(!workers.take(1, Relaxed));
        drop(permit);
        workers.waiting.store(1, SeqCst);
        assert!(workers.try_realtime().is_none());
        workers.waiting.store(0, SeqCst);
        assert!(workers.enter().is_some());
    }
}
