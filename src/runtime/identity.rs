//! Stable identities and the lifetime of per-object execution plans.
//! Public identifiers and snapshots never own an execution plan.
use super::management::PROCESS;
use std::sync::{
    Arc, OnceLock,
    atomic::{AtomicBool, AtomicU64, Ordering},
};

/// Identity within this process. Layout changes do not allocate a new identity.
#[derive(Debug, Copy, Clone, PartialEq, Eq, Hash, Ord, PartialOrd)]
pub struct ObjectId(pub(crate) u64);
impl ObjectId {
    pub(crate) fn fresh() -> Self {
        static NEXT: AtomicU64 = AtomicU64::new(1);
        Self(NEXT.fetch_add(1, Ordering::Relaxed))
    }
}

// Only live objects (including candidates for SAME_OBJ) keep this token alive.
// A public ObjectId or a statistics snapshot never extends the owner's lifetime.
#[derive(Debug, Clone)]
pub(crate) struct Owner(Arc<Lifetime>);
#[derive(Debug)]
struct Lifetime {
    id: ObjectId,
    observed: AtomicBool,
    plans: OnceLock<Box<super::exploration::Profiles>>,
}
impl Owner {
    pub(crate) fn profiles(&self) -> &super::exploration::Profiles {
        self.0.plans.get_or_init(Default::default)
    }
    pub(crate) fn fresh() -> Self {
        Self(Arc::new(Lifetime {
            id: ObjectId::fresh(),
            observed: AtomicBool::new(false),
            plans: OnceLock::new(),
        }))
    }
    pub(crate) fn id(&self) -> ObjectId {
        self.0.id
    }
    pub(crate) fn observe(&self) -> ObjectId {
        if !self.0.observed.load(Ordering::Relaxed) {
            self.0.observed.store(true, Ordering::Relaxed);
        }
        self.0.id
    }
}
impl Drop for Lifetime {
    fn drop(&mut self) {
        if *self.observed.get_mut()
            && let Some(rt) = PROCESS.get()
        {
            rt.observations.retire(self.id);
        }
    }
}
