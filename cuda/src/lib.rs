//! Internal driver boundary. No public Rust data types depend on CUDA handles.
#![deny(unsafe_op_in_unsafe_fn)]
mod context;
pub use context::{Device, Engine, devices};

#[derive(Debug, Clone)]
pub enum Failure {
    Unavailable(String),
    Driver(String),
    Capacity,
    Invalid,
    Arithmetic { index: usize, code: u32 },
}
pub type Result<T> = std::result::Result<T, Failure>;
mod plan;
pub use plan::{Format, Op, Plan, Precision};
