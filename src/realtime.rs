//! Fixed-shape CPU and optional CUDA calculations for a host-controlled loop.
//!
//! To prepare on a GPU, enable `cuda` and `realtime` and request GPU placement
//! before preparation. CPU and automatic placement keep the caller on the CPU.
//! `execute` waits for completion. Use `submit` followed by
//! `try_complete` for a nonblocking host loop with one outstanding step.
//!
//! Enable the `realtime` feature and import [PrepareRealtime]. Prepare and
//! finish outside the loop. Each execution reads a complete input and
//! publishes a new state only on success. The host owns scheduling, timing
//! and the response to busy or late steps. There is no hard deadline guarantee.
//!
//! ```
//! use wishbone::{prelude::*, discrete::Boundary, realtime::*};
//! # fn main() -> wishbone::Result<()> {
//! Runtime::DEFAULT.start()?;
//! let zero = scalar!(Real, F64, 0.0);
//! let half = scalar!(Real, F64, 0.5);
//! let mut field = Tensor::new([Axis::new(3, None)], Fill(zero))?;
//! let mut step = (&mut field).result_in(SAME_OBJ).prepare_realtime()?
//!     .stencil([Boundary::PRESERVE], |x| {
//!         x.offset([-1]).scalar_addition(x.offset([1])).scalar_multiplication(&half)
//!     })?;
//! // Called by the host for each new boundary value.
//! let mut update = |boundary| -> Result<_, StepError<1>> {
//!     step.write_component(Canonical([1]), boundary)?;
//!     step.execute()?;
//!     step.read_component(Canonical([2]))
//! };
//! assert_eq!(update(scalar!(Real, F64, 2.0)), Ok(scalar!(Real, F64, 1.0)));
//! assert_eq!(update(scalar!(Real, F64, 4.0)), Ok(scalar!(Real, F64, 2.0)));
//! step.finish();
//! # Ok(()) }
//! ```
//!
//! Importing the ordinary prelude alone keeps the extension out of scope.
//! ```compile_fail
//! use wishbone::prelude::*;
//! fn prepare(x: &Tensor<Real, F64, 1>) {
//!     x.result_in(NEW_OBJ).prepare_realtime();
//! }
//! ```

#[cfg(feature = "cuda")]
mod cuda;
#[cfg(feature = "cuda")]
pub use cuda::{
    Completion,
    Completion::{Complete, Pending},
    Observed,
};
mod execution;
mod preparation;

pub use execution::{Prepared, StepError, StepStatistics};
pub use preparation::{Preparation, PrepareRealtime};
