//! Single-caller execution and host publication with preallocated numerical storage.
use crate::{
    Canonical, DType, Domain, Reason, Scalar, Storage, Tensor,
    index::coords,
    local::Program,
    memory::{Allocation, Claim},
    runtime::scope::{self, Active},
    storage::Buffer,
};
use std::{borrow::BorrowMut, fmt, sync::Arc};

/// A fixed-size failure. Coordinates are canonical and one-based.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum StepError<const N: usize> {
    /// The plan or a required worker is already busy.
    Busy,
    /// No outstanding GPU submission to collect.
    #[cfg(feature = "cuda")]
    NoSubmission,
    /// Asynchronous execution requires a GPU plan.
    #[cfg(feature = "cuda")]
    RequiresGpu,
    /// The device or submission worker failed. Retire this plan.
    #[cfg(feature = "cuda")]
    Device,
    /// The selected readback set does not contain this component.
    #[cfg(feature = "cuda")]
    Unobserved([usize; N]),
    /// The caller is outside the task grant that prepared this step.
    WrongScope,
    /// A component address lies outside the fixed axes.
    Position([usize; N]),
    /// The first failing output in canonical order.
    Arithmetic {
        /// Mathematical failure from the scalar operation.
        reason: Reason,
        /// Position of the output that failed.
        coordinate: [usize; N],
    },
}

impl<const N: usize> fmt::Display for StepError<N> {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::Busy => f.write_str("calculation busy"),
            #[cfg(feature = "cuda")]
            Self::NoSubmission => f.write_str("no outstanding submission"),
            #[cfg(feature = "cuda")]
            Self::Device => f.write_str("prepared CUDA execution failed"),
            #[cfg(feature = "cuda")]
            Self::RequiresGpu => f.write_str("operation requires a prepared GPU calculation"),
            #[cfg(feature = "cuda")]
            Self::Unobserved(c) => write!(f, "component outside the observation set at {c:?}"),
            Self::WrongScope => f.write_str("outside the prepared execution scope"),
            Self::Position(c) => write!(f, "component outside the fixed axes at {c:?}"),
            Self::Arithmetic { reason, coordinate } => write!(f, "{reason:?} at {coordinate:?}"),
        }
    }
}
impl<const N: usize> std::error::Error for StepError<N> {}

/// Saturating counters local to this calculation, independent of runtime collection.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct StepStatistics {
    /// Executions that committed a complete state.
    pub completed: u64,
    /// Requests declined because the plan or CPU permit was busy.
    pub busy: u64,
    /// Executions rejected for a scope, placement, arithmetic or device error.
    pub failed: u64,
}

/// A fixed formula, its input state and reserved output and evaluation storage.
#[must_use = "execute the prepared calculation"]
pub struct Prepared<D: Domain, T: DType, const N: usize, S> {
    // Join the worker before releasing the enclosing task reservation.
    #[cfg(feature = "cuda")]
    pub(super) gpu: Option<super::cuda::Worker<D, T>>,
    pub(super) active: Active,
    pub(super) state: S,
    pub(super) scratch: Option<Allocation<Scalar<D, T>>>,
    pub(super) stack: Allocation<Scalar<D, T>>,
    pub(super) program: Program<D, T, N>,
    pub(super) _instructions: Claim,
    pub(super) statistics: StepStatistics,
}

pub(super) fn in_scope(active: &Active) -> bool {
    match active {
        Active::Process(_) => true,
        Active::Task(owner) => scope::task().is_some_and(|task| Arc::ptr_eq(owner, &task)),
    }
}

// Preparation detaches shared payloads. The state cannot escape until finish.
pub(super) fn private<D: Domain, T: DType>(
    storage: &mut Storage<D, T>,
) -> &mut Allocation<Scalar<D, T>> {
    let Buffer::Dense(data) = &mut storage.buffer else {
        unreachable!("prepared dense storage")
    };
    Arc::get_mut(data).expect("prepared storage is exclusive")
}

impl<D: Domain, T: DType, const N: usize, S: BorrowMut<Tensor<D, T, N>>> Prepared<D, T, N, S> {
    /// Run one step to completion. GPU execution waits for the submission worker.
    /// An error preserves the complete state at entry, including prior component writes.
    pub fn execute(&mut self) -> Result<(), StepError<N>> {
        #[cfg(feature = "cuda")]
        if self.gpu.is_some() {
            self.submit()?;
            return self.complete(true).map(|_| ());
        }
        let outcome = self.advance();
        self.record(outcome)
    }

    pub(super) fn record(&mut self, outcome: Result<(), StepError<N>>) -> Result<(), StepError<N>> {
        let count = match outcome {
            Ok(()) => &mut self.statistics.completed,
            Err(StepError::Busy) => &mut self.statistics.busy,
            Err(_) => &mut self.statistics.failed,
        };
        *count = count.saturating_add(1);
        outcome
    }

    fn advance(&mut self) -> Result<(), StepError<N>> {
        if !in_scope(&self.active) {
            return Err(StepError::WrongScope);
        }
        let _permit = match &self.active.workers {
            Some(workers) => Some(workers.try_realtime().ok_or(StepError::Busy)?),
            None => None,
        };
        let field = self.state.borrow_mut();
        let input = private(&mut field.storage);
        let stack = &mut *self.stack;
        let scratch = self.scratch.as_mut().expect("reserved CPU output");
        for (i, out) in scratch.iter_mut().enumerate() {
            let c = coords(&field.axes, i);
            *out = self
                .program
                .evaluate_component(
                    &field.axes,
                    (i, c),
                    stack,
                    |j| input[j],
                    |x, op, y| {
                        if let Some((reason, _)) = x.binary_issue(op, &y) {
                            return Err(reason);
                        }
                        x.binary_validated(op, y).map_err(|e| e.reason)
                    },
                    |e| e.reason,
                )
                .map_err(|reason| StepError::Arithmetic {
                    reason,
                    coordinate: c,
                })?;
        }
        std::mem::swap(input, scratch);
        Ok(())
    }

    pub(super) fn offset(&self, Canonical(c): Canonical<N>) -> Result<usize, StepError<N>> {
        if !in_scope(&self.active) {
            return Err(StepError::WrongScope);
        }
        let mut i = 0;
        for (p, axis) in c.into_iter().zip(&self.state.borrow().axes) {
            if p == 0 || p > axis.len {
                return Err(StepError::Position(c));
            }
            i = i * axis.len + (p - 1);
        }
        Ok(i)
    }

    /// Read a component from the current state without constructing a view.
    pub fn read_component(&self, at: Canonical<N>) -> Result<Scalar<D, T>, StepError<N>> {
        let i = self.offset(at)?;
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &self.gpu
            && gpu.pending()
        {
            return Err(StepError::Busy);
        }
        Ok(self.state.borrow().storage.get(i))
    }

    /// Supply a typed component immediately, before or between executions.
    pub fn write_component(
        &mut self,
        at: Canonical<N>,
        value: Scalar<D, T>,
    ) -> Result<(), StepError<N>> {
        let i = self.offset(at)?;
        #[cfg(feature = "cuda")]
        if let Some(gpu) = &mut self.gpu {
            gpu.write(i, value)?;
        }
        private(&mut self.state.borrow_mut().storage)[i] = value;
        Ok(())
    }

    /// Snapshot the execution counts without consulting the runtime logger.
    pub fn statistics(&self) -> StepStatistics {
        self.statistics
    }

    /// Release preparation resources and return the selected tensor or exclusive borrow.
    /// Call outside the time-sensitive loop. Collect a GPU submission first.
    /// An uncollected step is discarded, including during drop.
    pub fn finish(self) -> S {
        self.state
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{
        prelude::*,
        runtime::{CPU, threads},
    };

    #[test]
    fn busy_step_keeps_input_and_can_resume() -> crate::Result<()> {
        use crate::realtime::PrepareRealtime;
        let rt = Runtime::DEFAULT.limit(CPU, threads(1)).start()?;
        let one = scalar!(Real, F64, 1.);
        let input = Tensor::new([Axis::new(1, None)], Fill(one))?;
        let mut step = (&input)
            .result_in(NEW_OBJ)
            .prepare_realtime()?
            .map(|x| x.additive_inverse())?;
        let permit = rt.workers.as_ref().unwrap().enter().unwrap();
        assert_eq!(step.execute(), Err(StepError::Busy));
        assert_eq!(step.read_component(Canonical([1])), Ok(one));
        assert_eq!(step.statistics().busy, 1);
        drop(permit);
        step.execute().unwrap();
        assert_eq!(
            step.finish().read_component(Flat(1))?,
            scalar!(Real, F64, -1.)
        );
        Ok(())
    }
}
