// A tight ordinary loop can otherwise reacquire the binding indefinitely
// while a prepared worker sleeps. Take a turn *before* blocking. Preserve
// exclusive binding for green contexts, including on driver errors.
#[derive(Debug, Default)]
pub(super) struct BindingLock {
    serving: std::sync::Mutex<usize>,
    #[cfg(feature = "realtime")]
    next: std::sync::atomic::AtomicUsize,
    #[cfg(feature = "realtime")]
    changed: std::sync::Condvar,
}
pub(super) struct BindingGuard<'a> {
    _turn: std::sync::MutexGuard<'a, usize>,
    #[cfg(feature = "realtime")]
    owner: &'a BindingLock,
}
impl BindingLock {
    pub(super) fn acquire(&self) -> BindingGuard<'_> {
        #[cfg(feature = "realtime")]
        let ticket = self.next.fetch_add(1, std::sync::atomic::Ordering::Relaxed);
        let turn = self.serving.lock().unwrap_or_else(|e| e.into_inner());
        #[cfg(feature = "realtime")]
        let turn = self
            .changed
            .wait_while(turn, |n| *n != ticket)
            .unwrap_or_else(|e| e.into_inner());
        BindingGuard {
            _turn: turn,
            #[cfg(feature = "realtime")]
            owner: self,
        }
    }
}
#[cfg(feature = "realtime")]
impl Drop for BindingGuard<'_> {
    fn drop(&mut self) {
        *self._turn = self._turn.wrapping_add(1);
        // Only the next ticket can advance. notify_one could wake a later ticket.
        self.owner.changed.notify_all();
    }
}

#[cfg(all(test, feature = "realtime"))]
#[test]
fn an_ordinary_caller_cannot_overtake_a_waiting_worker() {
    use std::{
        sync::atomic::Ordering,
        thread,
        time::{Duration, Instant},
    };
    let gate = BindingLock::default();
    let held = gate.acquire();
    thread::scope(|scope| {
        let worker = scope.spawn(|| {
            let turn = gate.acquire();
            assert_eq!(*turn._turn, 1);
        });
        let deadline = Instant::now() + Duration::from_secs(5);
        while gate.next.load(Ordering::Relaxed) != 2 {
            if Instant::now() >= deadline {
                drop(held);
                panic!("worker never requested the context");
            }
            thread::yield_now();
        }
        drop(held);
        assert_eq!(*gate.acquire()._turn, 2);
        worker.join().unwrap();
    });
}
