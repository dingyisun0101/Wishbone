//! One outstanding submission per prepared device calculation.
mod api;
mod worker;

pub use api::{Completion, Observed};
pub(super) use worker::Worker;
