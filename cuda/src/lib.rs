//! Internal driver boundary. No public Rust data types depend on CUDA handles.
#![deny(unsafe_op_in_unsafe_fn)]
mod context;
#[cfg(feature = "realtime")]
pub use context::ResidentLocal;
pub use context::{
    Border, Csr, Destination, Device, Encoding, Engine, Formula, Gather, HostBlock, Instruction,
    Operator, Pinned, RealFunction, SparseMode, Target, devices,
};

#[derive(Debug, Clone)]
pub enum Failure {
    Unavailable(String),
    Driver(String),
    Capacity,
    Invalid,
    Arithmetic {
        index: usize,
        code: u32,
    },
    Product {
        output: usize,
        term: usize,
        code: u32,
    },
}
/// Immutable host generation plus an affine element selection. Keeping the
/// generation alive prevents allocator address reuse from yielding a hit.
#[derive(Clone)]
pub struct InputId {
    pub generation: std::sync::Arc<()>,
    pub region: [usize; 4],
}
impl InputId {
    pub(crate) fn fresh() -> Self {
        Self {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        }
    }
}
/// A contiguous copy within a window union. The caller associates an
/// immutable identifier with exactly the bytes copied from that source.
#[derive(Clone, Debug)]
pub struct Copied {
    pub generation: std::sync::Arc<()>,
    pub origin: usize,
    pub start: usize,
    pub len: usize,
}
impl PartialEq for InputId {
    fn eq(&self, rhs: &Self) -> bool {
        std::sync::Arc::ptr_eq(&self.generation, &rhs.generation) && self.region == rhs.region
    }
}
impl Eq for InputId {}
pub type Result<T> = std::result::Result<T, Failure>;
mod plan;
pub use plan::{Format, Op, Plan, Precision};
