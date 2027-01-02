//! Submission, checked completion and optional selective readback.
use crate::realtime::{
    Prepared, StepError, StepStatistics,
    execution::{in_scope, private},
};
use crate::{Canonical, DType, Domain, Scalar, Tensor, index::coords, memory::Allocation, policy};
use std::borrow::BorrowMut;

/// Result of a nonblocking completion check.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Completion {
    /// The step was successful and its result is available.
    Complete,
    /// The outstanding step has no result yet.
    Pending,
}

impl<D: Domain, T: DType, const N: usize, S: BorrowMut<Tensor<D, T, N>>> Prepared<D, T, N, S> {
    /// Hand one GPU step to the worker. Only one submission may be outstanding.
    /// Check `try_complete` before reading, writing or submitting again.
    pub fn submit(&mut self) -> Result<(), StepError<N>> {
        let result = if !in_scope(&self.active) {
            Err(StepError::WrongScope)
        } else if let Some(gpu) = &mut self.gpu {
            gpu.submit()
        } else {
            Err(StepError::RequiresGpu)
        };
        if result.is_err() {
            self.record(result)
        } else {
            Ok(())
        }
    }

    /// Check once without waiting or invoking CUDA. Each outcome can be collected once.
    pub fn try_complete(&mut self) -> Result<Completion, StepError<N>> {
        self.complete(false)
    }

    pub(in crate::realtime) fn complete(&mut self, wait: bool) -> Result<Completion, StepError<N>> {
        if !in_scope(&self.active) {
            return Err(StepError::WrongScope);
        }
        let gpu = self.gpu.as_mut().ok_or(StepError::RequiresGpu)?;
        let field = self.state.borrow_mut();
        let outcome = gpu.complete(wait, private(&mut field.storage), |i| {
            coords(&field.axes, i)
        });
        match outcome {
            Ok(Completion::Pending) | Err(StepError::NoSubmission) => return outcome,
            _ => self.record(outcome.map(|_| ()))?,
        }
        outcome
    }

    /// During setup, restrict recurring GPU downloads to these canonical positions.
    /// The full tensor stays on the device until `Observed::finish` succeeds.
    /// Dropping the observation session discards its unpublished changes.
    pub fn observe_components<const K: usize>(
        mut self,
        positions: [Canonical<N>; K],
    ) -> crate::Result<Observed<D, T, N, S>> {
        if !in_scope(&self.active) {
            return Err(policy::invalid("observe in the original execution scope"));
        }
        let gpu = self
            .gpu
            .as_ref()
            .ok_or_else(|| policy::unsupported("selective observations require CUDA execution"))?;
        if gpu.pending() {
            return Err(policy::invalid(
                "collect the pending step before selecting observations",
            ));
        }
        let mut offsets = Allocation::filled(K, 0)?;
        for (index, position) in offsets.iter_mut().zip(positions) {
            *index = self.offset(position).map_err(|_| {
                crate::index::problem(crate::Reason::OutOfRange, "observation outside tensor axes")
            })?;
        }
        offsets.sort_unstable();
        if offsets.windows(2).any(|w| w[0] == w[1]) {
            return Err(crate::index::problem(
                crate::Reason::Duplicate,
                "duplicate observation",
            ));
        }
        gpu.observe::<N>(offsets, private(&mut self.state.borrow_mut().storage))
            .map_err(|_| policy::invalid("observation selection requires an idle GPU plan"))?;
        Ok(Observed(self))
    }
}

/// A GPU calculation with explicitly selected per-step observations. Its
/// borrowed host tensor is published only by a successful `finish`.
#[must_use = "finish the observation session to publish the complete tensor"]
pub struct Observed<D: Domain, T: DType, const N: usize, S>(Prepared<D, T, N, S>);

impl<D: Domain, T: DType, const N: usize, S: BorrowMut<Tensor<D, T, N>>> Observed<D, T, N, S> {
    /// Advance one device step synchronously and read back the selected positions.
    pub fn execute(&mut self) -> Result<(), StepError<N>> {
        self.0.execute()
    }
    /// Submit a device step without waiting.
    pub fn submit(&mut self) -> Result<(), StepError<N>> {
        self.0.submit()
    }
    /// Collect selected outputs once the worker completes.
    pub fn try_complete(&mut self) -> Result<Completion, StepError<N>> {
        self.0.try_complete()
    }
    /// Read a selected component. Other valid positions return `Unobserved`.
    pub fn read_component(&self, at: Canonical<N>) -> Result<Scalar<D, T>, StepError<N>> {
        let i = self.0.offset(at)?;
        self.0.gpu.as_ref().unwrap().read(i, at.0)
    }
    /// Stage an input at any valid component, including unobserved positions.
    pub fn write_component(
        &mut self,
        at: Canonical<N>,
        value: Scalar<D, T>,
    ) -> Result<(), StepError<N>> {
        let i = self.0.offset(at)?;
        self.0.gpu.as_ref().unwrap().write(i, value)
    }
    /// Snapshot local submission and completion counters.
    pub fn statistics(&self) -> StepStatistics {
        self.0.statistics()
    }
    /// Wait for any outstanding step, then transfer and publish the whole state.
    /// Failure leaves the host tensor as it was when observation began.
    pub fn finish(mut self) -> Result<S, StepError<N>> {
        if !in_scope(&self.0.active) {
            return Err(StepError::WrongScope);
        }
        if self.0.gpu.as_ref().unwrap().pending() {
            self.0.complete(true)?;
        }
        self.0
            .gpu
            .as_mut()
            .unwrap()
            .download(private(&mut self.0.state.borrow_mut().storage))?;
        Ok(self.0.state)
    }
}
