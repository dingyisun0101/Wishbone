//! Fallible setup. The host can discard the builder without changing the receiver.
use super::Prepared;
use crate::accelerator::Route;
use crate::{
    Axis, AxisRef, Boundary, Calculation, DType, Domain, Error, Expression, Neighborhood, Result,
    Runtime, Scalar, Tensor, TensorSource,
    local::{Program, Step},
    memory::Allocation,
    policy,
    runtime::scope::Active,
    storage::Buffer,
};
use std::{borrow::BorrowMut, sync::Arc};

/// Prepare a tensor calculation after specifying `NEW_OBJ` or `SAME_OBJ`.
pub trait PrepareRealtime {
    /// A builder with the selected ownership and fixed scalar type.
    type Builder;

    /// Bind to the current runtime or task grant and reserve a full output.
    /// Supports real and complex F32 and F64. Required GPU execution needs CUDA.
    fn prepare_realtime(self) -> Result<Self::Builder>;
}

/// Choose one formula and reserve its working memory before entering the loop.
#[must_use = "select a formula to prepare"]
pub struct Preparation<D: Domain, T: DType, const N: usize, S> {
    #[cfg(feature = "cuda")]
    device: Option<crate::Execution>,
    state: S,
    active: Active,
    scratch: Allocation<Scalar<D, T>>,
}

const OP: &str = "prepare_realtime";

impl<D: Domain, T: DType, const N: usize> PrepareRealtime
    for Calculation<Tensor<D, T, N>, &Tensor<D, T, N>>
{
    type Builder = Preparation<D, T, N, Tensor<D, T, N>>;

    fn prepare_realtime(self) -> Result<Self::Builder> {
        let _scope = self.enter(Route::Prepared(OP))?;
        Preparation::start(self.slot.storage.len, || self.slot.duplicate())
    }
}

impl<'a, D: Domain, T: DType, const N: usize> PrepareRealtime
    for Calculation<Tensor<D, T, N>, &'a mut Tensor<D, T, N>>
{
    type Builder = Preparation<D, T, N, &'a mut Tensor<D, T, N>>;

    fn prepare_realtime(self) -> Result<Self::Builder> {
        let _scope = self.enter(Route::Prepared(OP))?;
        Preparation::start(self.slot.storage.len, || Ok(self.slot))
    }
}

impl<D: Domain, T: DType, const N: usize, S: BorrowMut<Tensor<D, T, N>>> Preparation<D, T, N, S> {
    // Setup may wait for CPU capacity. Only execution uses fail-fast admission.
    fn start(len: usize, state: impl FnOnce() -> Result<S>) -> Result<Self> {
        if !T::NATIVE_FLOAT {
            return Err(policy::unsupported("realtime requires F32 or F64").during(OP));
        }
        let active = Runtime::active()?;
        #[cfg(feature = "cuda")]
        let device = policy::selection().filter(|target| target.required());
        // Copy the host identity without dispatching a numerical conversion.
        #[cfg(feature = "cuda")]
        let _host = policy::Scope::enter(Some(crate::Execution::Cpu));
        let (scratch, state) = {
            let _permit = active.workers.as_ref().and_then(|pool| pool.enter());
            (Allocation::filled(len, Scalar::zero())?, state()?)
        };
        Ok(Self {
            #[cfg(feature = "cuda")]
            device,
            active,
            scratch,
            state,
        })
    }

    /// Build a pointwise formula once. Each execution applies it to the current state.
    pub fn map(
        self,
        build: impl FnOnce(Expression<D, T, 0>) -> Expression<D, T, 0>,
    ) -> Result<Prepared<D, T, N, S>> {
        self.prepare(|_| Ok(Program::map(build)))
    }

    /// Fix the offsets, coefficients and boundary rule for every tensor axis.
    pub fn stencil(
        self,
        boundary: [Boundary; N],
        build: impl FnOnce(Neighborhood<D, T, N>) -> Expression<D, T, N>,
    ) -> Result<Prepared<D, T, N, S>> {
        self.prepare(|_| Ok(Program::stencil(boundary, build)))
    }

    /// Capture the current kernel values and axis correspondence for repeated convolution.
    pub fn convolution<const K: usize>(
        self,
        kernel: &impl TensorSource<D, T, K>,
        axes: [(impl Into<AxisRef>, Boundary); K],
    ) -> Result<Prepared<D, T, N, S>> {
        self.prepare(|shape| Program::convolution(shape, kernel, axes))
    }

    fn prepare(
        mut self,
        build: impl FnOnce(&[Axis; N]) -> Result<Program<D, T, N>>,
    ) -> Result<Prepared<D, T, N, S>> {
        if !super::execution::in_scope(&self.active) {
            return Err(policy::invalid("prepare in the original execution scope").during(OP));
        }
        let permit = self.active.workers.as_ref().and_then(|pool| pool.enter());
        let program = build(&self.state.borrow().axes)?;
        if program.code.iter().any(|s| matches!(s, Step::Function(_))) {
            return Err(policy::unsupported(
                "realtime supports arithmetic, negation and conjugation",
            )
            .during(OP));
        }
        let bytes = program
            .code
            .capacity()
            .checked_mul(size_of::<Step<D, T, N>>())
            .ok_or_else(|| Error::capacity(OP))?;
        let instructions = self.active.budget.claim(bytes, false)?;
        let stack = Allocation::filled(program.stack_depth(), Scalar::zero())?;
        let scratch = Some(self.scratch);
        #[cfg(feature = "cuda")]
        let mut scratch = scratch;
        #[cfg(feature = "cuda")]
        let gpu = if let Some(target) = self.device {
            let field = self.state.borrow();
            let mut payload = scratch.take().unwrap();
            for (dest, value) in payload.iter_mut().zip(field.storage.iter()) {
                *dest = value;
            }
            let resident =
                crate::accelerator::prepare_local(target, &field.axes, &program, &payload)?;
            Some(super::cuda::Worker::new(resident, payload)?)
        } else {
            None
        };
        let storage = &mut self.state.borrow_mut().storage;
        if let Buffer::Dense(data) = &mut storage.buffer
            && let Some(private) = Arc::get_mut(data)
        {
            // Retire any prior device generation now, outside execution.
            let _: &mut [_] = private;
        } else {
            let mut dense = Allocation::filled(storage.len, Scalar::zero())?;
            for (out, value) in dense.iter_mut().zip(storage.iter()) {
                *out = value;
            }
            storage.buffer = Buffer::Dense(Arc::new(dense));
        }
        drop(permit);
        Ok(Prepared {
            active: self.active,
            state: self.state,
            #[cfg(feature = "cuda")]
            gpu,
            scratch,
            stack,
            program,
            _instructions: instructions,
            statistics: Default::default(),
        })
    }
}
