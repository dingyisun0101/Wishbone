//! Executable-only controls for the comparison driver.
use crate::{Collection, Execution, Runtime};
use std::{
    cell::{Cell, RefCell},
    collections::BTreeMap,
};
thread_local! {
 static DIRECT:Cell<bool>=const{Cell::new(false)};
 static AUDIT:RefCell<Option<Log>>=const{RefCell::new(None)};
}
#[derive(Default, serde::Serialize)]
pub struct Log {
    requests: Vec<String>,
    kernels: BTreeMap<String, usize>,
    workers: usize,
}
/// Enable direct invocation of checked CPU request bodies in an isolated comparison process.
pub fn direct(active: bool) {
    if active {
        let config = Runtime::current().unwrap().statistics().config();
        assert_eq!(config.execution, Execution::Cpu);
        assert_eq!(config.collection, Collection::DISABLED);
    }
    DIRECT.set(active)
}
pub(crate) fn bypass() -> bool {
    DIRECT.get()
}
/// Start a separate untimed fingerprint pass.
pub fn begin() {
    AUDIT.with_borrow_mut(|a| *a = Some(Log::default()))
}
/// Finish the fingerprint pass.
pub fn end() -> Log {
    AUDIT.with_borrow_mut(|a| a.take().unwrap())
}
pub(crate) fn active() -> bool {
    AUDIT.with_borrow(Option::is_some)
}
pub(crate) fn record(event: impl FnOnce() -> String) {
    AUDIT.with_borrow_mut(|a| {
        if let Some(a) = a {
            a.requests.push(event())
        }
    });
}
pub(crate) fn workers(count: usize) {
    AUDIT.with_borrow_mut(|a| {
        if let Some(a) = a {
            a.workers = a.workers.max(count)
        }
    });
}
pub(crate) fn kernel(name: impl FnOnce() -> String) {
    AUDIT.with_borrow_mut(|a| {
        if let Some(a) = a {
            *a.kernels.entry(name()).or_default() += 1
        }
    });
}
