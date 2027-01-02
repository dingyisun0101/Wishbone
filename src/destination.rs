//! The destination is part of the chain's static type. Only completed steps can finish.
use crate::accelerator::Route;
use crate::{Failed, Result};
use std::marker::PhantomData;

/// Select independent result identity.
#[derive(Debug)]
pub struct NewObject;
/// Select continued result identity.
#[derive(Debug)]
pub struct SameObject;
/// Borrow the source for an independent calculation.
pub const NEW_OBJ: NewObject = NewObject;
/// Update an exclusive receiver or consume an owner for dtype conversion.
pub const SAME_OBJ: SameObject = SameObject;

/// Select an identity once, before any numerical method.
pub trait ResultIn<D>: Sized {
    /// Permitted chain for this receiver and destination.
    type Chain;
    /// Start a calculation without running work or allocating a result.
    fn result_in(self, destination: D) -> Self::Chain;
}

/// Operation sequence with a type-checked source and destination.
#[must_use = "finish a successful calculation to obtain its result"]
#[derive(Debug)]
pub struct Calculation<T, S> {
    pub(crate) slot: S,
    placement: Option<crate::Execution>,
    marker: PhantomData<T>,
}
impl<T, S> Calculation<T, S> {
    /// Require this placement for subsequent steps in this calculation only.
    /// The selection never changes the process default or the result's identity.
    pub fn execute_on(mut self, target: impl Into<crate::Execution>) -> Self {
        self.placement = Some(target.into());
        self
    }
    pub(crate) fn enter(&self, operation: Route) -> Result<crate::policy::Scope> {
        crate::accelerator::enter(self.placement, operation)
            .map_err(|error| error.during(operation.label()))
    }
    pub(crate) fn new(slot: S) -> Self {
        Self {
            slot,
            placement: crate::policy::selection(),
            marker: PhantomData,
        }
    }
}
/// Ownership transfer permits a dtype change without a new identity.
#[derive(Debug)]
pub struct Transfer<T>(pub(crate) T);
/// Failed consuming steps give back the typed input. A successful transfer remains SAME_OBJ.
pub type Recovery<T, U> = std::result::Result<Calculation<U, Transfer<U>>, Failed<T>>;
impl<T> Calculation<T, Transfer<T>> {
    pub(crate) fn transfer<U>(
        self,
        operation: Route,
        work: impl FnOnce(&T) -> Result<U>,
    ) -> Recovery<T, U> {
        let _scope = match self.enter(operation) {
            Ok(scope) => scope,
            Err(error) => {
                return Err(Failed {
                    input: self.slot.0,
                    error: Box::new(error),
                });
            }
        };
        let input = self.slot.0;
        match work(&input) {
            Ok(value) => Ok(Calculation::new(Transfer(value))),
            Err(error) => Err(Failed {
                input,
                error: Box::new(error),
            }),
        }
    }
    /// A scalar fits in the result itself. Reuse the borrowed calculation so
    /// the consuming path enters the same placement and observation scope once.
    pub(crate) fn recover_scalar<U>(
        self,
        work: impl FnOnce(Calculation<T, &T>) -> Result<Output<U>>,
    ) -> Recovery<T, U> {
        let borrowed = Calculation {
            slot: &self.slot.0,
            placement: self.placement,
            marker: PhantomData,
        };
        match work(borrowed) {
            Ok(output) => Ok(Calculation {
                placement: output.placement,
                slot: Transfer(output.finish()),
                marker: PhantomData,
            }),
            Err(error) => Err(Failed {
                input: self.slot.0,
                error: Box::new(error),
            }),
        }
    }
    /// Reuse an atomic in-place step and recover the last successful owner on error.
    pub(crate) fn update_owner(
        mut self,
        operation: Route,
        work: impl FnOnce(&mut T) -> Result<()>,
    ) -> Recovery<T, T> {
        match self
            .enter(operation)
            .and_then(|_scope| work(&mut self.slot.0))
        {
            Ok(()) => Ok(self),
            Err(error) => Err(Failed {
                input: self.slot.0,
                error: Box::new(error),
            }),
        }
    }
    /// Rebind the owned object at its current static dtype.
    pub fn finish(self) -> T {
        self.slot.0
    }
}
/// Intermediate owned result after a successful independent step.
#[derive(Debug)]
pub struct Owned<T>(pub(crate) T);
/// A calculation with an independent result.
pub type Output<T> = Calculation<T, Owned<T>>;
impl<T> Output<T> {
    pub(crate) fn ready(value: T) -> Self {
        Self::new(Owned(value))
    }
    /// Take the completed result without further computation.
    pub fn finish(self) -> T {
        self.slot.0
    }
}
impl<T> Calculation<T, &mut T> {
    /// End exclusive access. Every successful step already took effect.
    pub fn finish(self) {}
}
impl<'a, T> ResultIn<NewObject> for &'a T {
    type Chain = Calculation<T, &'a T>;
    fn result_in(self, _: NewObject) -> Self::Chain {
        Calculation::new(self)
    }
}
impl<'a, T> ResultIn<SameObject> for &'a mut T {
    type Chain = Calculation<T, &'a mut T>;
    fn result_in(self, _: SameObject) -> Self::Chain {
        Calculation::new(self)
    }
}

/// Internal transition rules. A step commits only after all fallible work succeeds.
pub trait Slot<T>: Sized {
    /// Source of the next calculation.
    type Next: Slot<T>;
    /// Whether to retain identity.
    const SAME: bool;
    /// Only an exclusive reference fixes the free axes of every step.
    const FIXED: bool = false;
    /// Obtain read-only access for evaluation.
    fn get(&self) -> &T;
    /// Publish only a complete successful step.
    fn commit(self, value: T) -> Self::Next;
    /// Move the arguments into exactly one branch, retaining exclusive access when available.
    fn dispatch<A>(
        self,
        arg: A,
        create: impl FnOnce(&T, A) -> Result<T>,
        update: impl FnOnce(&mut T, A) -> Result<()>,
    ) -> Result<Self::Next>;
}
/// Destinations permitting an independent result of another mathematical type.
pub trait Independent<T>: Slot<T> {}
impl<T> Independent<T> for &T {}
impl<T> Independent<T> for Owned<T> {}
impl<T> Slot<T> for &T {
    type Next = Owned<T>;
    const SAME: bool = false;
    fn get(&self) -> &T {
        self
    }
    fn dispatch<A>(
        self,
        arg: A,
        create: impl FnOnce(&T, A) -> Result<T>,
        _: impl FnOnce(&mut T, A) -> Result<()>,
    ) -> Result<Self::Next> {
        create(self, arg).map(Owned)
    }
    fn commit(self, value: T) -> Self::Next {
        Owned(value)
    }
}
impl<T> Slot<T> for Owned<T> {
    type Next = Self;
    const SAME: bool = true;
    fn get(&self) -> &T {
        &self.0
    }
    fn dispatch<A>(
        mut self,
        arg: A,
        _: impl FnOnce(&T, A) -> Result<T>,
        update: impl FnOnce(&mut T, A) -> Result<()>,
    ) -> Result<Self> {
        update(&mut self.0, arg)?;
        Ok(self)
    }
    fn commit(self, value: T) -> Self {
        Owned(value)
    }
}
impl<T> Slot<T> for &mut T {
    type Next = Self;
    const SAME: bool = true;
    const FIXED: bool = true;
    fn get(&self) -> &T {
        self
    }
    fn dispatch<A>(
        self,
        arg: A,
        _: impl FnOnce(&T, A) -> Result<T>,
        update: impl FnOnce(&mut T, A) -> Result<()>,
    ) -> Result<Self> {
        update(self, arg)?;
        Ok(self)
    }
    fn commit(self, value: T) -> Self {
        *self = value;
        self
    }
}
impl<T, S: Slot<T>> Calculation<T, S> {
    /// Execute a single scalar calculation, preserving explicit placement on
    /// the next step. Commit only after a successful kernel return.
    pub(crate) fn scalar_step(
        self,
        operation: Route,
        dtype: &'static str,
        work: impl FnOnce(&T) -> Result<T>,
    ) -> Result<Calculation<T, S::Next>> {
        crate::runtime::run_scalar(self.placement, operation, dtype, || {
            let value = work(self.slot.get())?;
            Ok(Calculation::new(self.slot.commit(value)))
        })
    }

    /// Scalar calculation that can change the static type of its result.
    pub(crate) fn scalar_output<U>(
        self,
        operation: Route,
        dtype: &'static str,
        work: impl FnOnce(&T) -> Result<U>,
    ) -> Result<Output<U>>
    where
        S: Independent<T>,
    {
        crate::runtime::run_scalar(self.placement, operation, dtype, || {
            work(self.slot.get()).map(Output::ready)
        })
    }

    pub(crate) fn dispatch<A>(
        self,
        operation: Route,
        arg: A,
        create: impl FnOnce(&T, A) -> Result<T>,
        update: impl FnOnce(&mut T, A) -> Result<()>,
    ) -> Result<Calculation<T, S::Next>> {
        let _scope = self.enter(operation)?;
        self.slot
            .dispatch(arg, create, update)
            .map(Calculation::new)
    }
    pub(crate) fn step(
        self,
        operation: Route,
        work: impl FnOnce(&T) -> Result<T>,
    ) -> Result<Calculation<T, S::Next>> {
        let _scope = self.enter(operation)?;
        let value = work(self.slot.get())?;
        Ok(Calculation::new(self.slot.commit(value)))
    }
}

/// A user-defined aggregate whose next state is assembled from a single
/// immutable snapshot. The implementing crate controls its invariants.
pub trait State: Sized {
    /// Validate invariant relationships between successive complete states.
    fn validate_successor(&self, successor: &Self) -> Result<()>;
}
/// Compose independently validated states in a single atomic proposal.
/// Nest pairs or implement State on a named aggregate for coupled constraints.
impl<A: State, B: State> State for (A, B) {
    fn validate_successor(&self, successor: &Self) -> Result<()> {
        self.0.validate_successor(&successor.0)?;
        self.1.validate_successor(&successor.1)
    }
}
impl<T: State, S: Slot<T>> Calculation<T, S> {
    /// Compute and validate a complete successor now. A failed proposal or
    /// validation leaves the receiver untouched. Side effects of the callback
    /// outside the aggregate are the caller's responsibility.
    pub fn transition(
        self,
        propose: impl FnOnce(&T) -> Result<T>,
    ) -> Result<Calculation<T, S::Next>> {
        let _scope = self.enter(Route::Host("transition"))?;
        let current = self.slot.get();
        let next = crate::runtime::run("transition", None, std::any::type_name::<T>(), 1, || {
            let next = propose(current)?;
            current.validate_successor(&next)?;
            Ok(next)
        })?;
        Ok(Calculation::new(self.slot.commit(next)))
    }
}

/// Model contract for an ordered sequence of proposals. Implementations must
/// preserve the complete original state on failure, including derived counts.
pub trait Sweep: State {
    /// Read-only model data as of the last accepted proposal.
    type Population;
    /// One requested change, interpreted by this model.
    type Change;
    /// Copy the state once when a new identity is requested.
    fn independent(&self) -> Result<Self>;
    /// Apply one complete sweep or roll back all changes. The callback receives
    /// the previous sweep number and returns None at the end of this sweep.
    fn apply_sweep(
        &mut self,
        propose: impl FnMut(&Self::Population, u64) -> Result<Option<Self::Change>>,
    ) -> Result<()>;
}

impl<T: Sweep, S: Slot<T>> Calculation<T, S> {
    /// Apply proposals in order. Each sees earlier changes. The entire sweep
    /// commits together. External side effects of the callback are independent.
    pub fn sweep(
        self,
        propose: impl FnMut(&T::Population, u64) -> Result<Option<T::Change>>,
    ) -> Result<Calculation<T, S::Next>> {
        let _scope = self.enter(Route::Host("sweep"))?;
        let slot = crate::runtime::run("sweep", None, std::any::type_name::<T>(), 1, || {
            self.slot.dispatch(
                propose,
                |original, f| {
                    let mut next = original.independent()?;
                    next.apply_sweep(f)?;
                    original.validate_successor(&next)?;
                    Ok(next)
                },
                T::apply_sweep,
            )
        })?;
        Ok(Calculation::new(slot))
    }
}
