//! Thread-local kernel observations. A scope belongs to one request, or
//! one borrowed worker block. Unwinding always restores the enclosing scope.
use super::record::LayoutChanges;
use crate::{Layout, StorageInfo};
use std::time::{Duration, Instant};

// Record actual kernel use rather than predicting it from a request name. No locks or
// timing calls occur inside the component loop. Nested observations restore the outer flag.
#[derive(Default, Clone, Copy)]
pub(crate) struct Path {
    pub(super) trials: u64,
    pub(super) trial_cost: Duration,
    pub(crate) emulated: bool,
    pub(crate) simd: bool,
    pub(crate) workers: usize,
    pub(super) device: Option<crate::Device>,
    pub(super) faer: bool,
    pub(super) blas: bool,
    pub(super) upload_bytes: u128,
    pub(super) download_bytes: u128,
}
thread_local! {
    static PATH: std::cell::Cell<Path> = const {std::cell::Cell::new(Path {trials:0,trial_cost:Duration::ZERO,emulated:false,simd:false,workers:0,device:None,faer:false,blas:false,upload_bytes:0,download_bytes:0})};
}
#[cfg(feature = "cuda")]
pub(crate) fn used_gpu(device: crate::Device, blas: bool, upload: usize, download: usize) {
    let mut p = PATH.get();
    p.device = Some(device);
    p.blas |= blas;
    p.upload_bytes += upload as u128;
    p.download_bytes += download as u128;
    PATH.set(p);
}
pub(crate) fn used_faer() {
    PATH.set(Path {
        faer: true,
        ..PATH.get()
    })
}
pub(crate) fn used_emulation() {
    PATH.set(Path {
        emulated: true,
        ..PATH.get()
    })
}
pub(super) fn trial(extra: Duration) {
    let mut p = PATH.get();
    p.trials += 1;
    p.trial_cost += extra;
    PATH.set(p)
}
pub(crate) fn used_simd() {
    PATH.set(Path {
        simd: true,
        ..PATH.get()
    })
}
/// Isolate this block from any request suspended on the worker.
pub(crate) fn observe_block<R>(f: impl FnOnce() -> R) -> (R, Path) {
    struct Restore(Path);
    impl Drop for Restore {
        fn drop(&mut self) {
            PATH.set(self.0)
        }
    }
    let _restore = Restore(PATH.take());
    let result = f();
    (result, PATH.get())
}
pub(crate) fn parallel_path(workers: usize, emulated: bool, simd: bool) {
    let path = PATH.get();
    PATH.set(Path {
        workers: workers.max(path.workers),
        emulated: emulated || path.emulated,
        simd: simd || path.simd,
        ..path
    });
}
pub(crate) fn observing() -> bool {
    OBSERVING.get()
}
// A request collects layout changes locally. No timer or lock is needed for an
// ordinary component write. Only committed requests contribute to the profile.
thread_local! {
    static LAYOUTS: std::cell::Cell<Option<LayoutChanges>> = const { std::cell::Cell::new(None) };
    static OBSERVING: std::cell::Cell<bool> = const { std::cell::Cell::new(false) };
}
pub(crate) fn layout_start() -> Option<Instant> {
    OBSERVING.get().then(Instant::now)
}
pub(crate) fn layout_changed(from: Layout, info: StorageInfo, started: Option<Instant>) {
    if from == info.layout || !OBSERVING.get() {
        return;
    }
    let elapsed = started.map(|start| start.elapsed()).unwrap_or_default();
    let mut changes = LAYOUTS.get().unwrap_or(LayoutChanges {
        from,
        to: from,
        count: 0,
        fused: 0,
        output_bytes: 0,
        elapsed: Duration::ZERO,
    });
    changes.count += 1;
    changes.to = info.layout;
    changes.fused += u64::from(started.is_none());
    changes.output_bytes += info.bytes as u128;
    changes.elapsed += elapsed;
    LAYOUTS.set(Some(changes));
}

/// A request's transient path, conversions and timing never require a shared lock.
pub(super) struct Scope {
    previous: Path,
    layouts: Option<LayoutChanges>,
    observing: bool,
    before: (Duration, u128),
    started: Instant,
}
pub(super) struct Sample {
    pub(super) path: Path,
    pub(super) layouts: Option<LayoutChanges>,
    pub(super) started: Instant,
    pub(super) elapsed: Duration,
    pub(super) memory_wait: Duration,
    pub(super) reserved: u128,
}
impl Scope {
    #[inline]
    pub(super) fn start() -> Self {
        Self {
            previous: PATH.take(),
            layouts: LAYOUTS.take(),
            observing: OBSERVING.replace(true),
            before: crate::memory::counters(),
            started: Instant::now(),
        }
    }
    #[inline]
    pub(super) fn finish(self) -> Sample {
        let elapsed = self.started.elapsed();
        let (wait, reserved) = crate::memory::counters();
        Sample {
            path: PATH.get(),
            layouts: LAYOUTS.get(),
            started: self.started,
            elapsed,
            memory_wait: wait - self.before.0,
            reserved: reserved - self.before.1,
        }
    }
}
impl Drop for Scope {
    fn drop(&mut self) {
        PATH.set(self.previous);
        LAYOUTS.set(self.layouts);
        OBSERVING.set(self.observing);
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn nested_observations_restore_the_enclosing_request_on_unwind() {
        let outer = Scope::start();
        used_simd();
        let failed = std::panic::catch_unwind(|| {
            let _nested = Scope::start();
            used_emulation();
            panic!("interrupted child");
        });
        assert!(failed.is_err());
        assert!(observing());
        let failed = std::panic::catch_unwind(|| {
            observe_block(|| {
                used_faer();
                panic!("interrupted worker");
            });
        });
        assert!(failed.is_err());
        let path = outer.finish().path;
        assert!(path.simd);
        assert!(!path.emulated && !path.faer);
        assert!(!observing());
    }
}
