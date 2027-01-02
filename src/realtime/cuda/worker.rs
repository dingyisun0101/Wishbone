//! One preallocated exchange per plan. The calling loop only tries the lock.
//! The worker performs even driver calls that CUDA labels asynchronous.
use crate::realtime::{Completion, StepError};
use crate::{DType, Domain, Error, Reason, Runtime, Scalar, memory::Allocation};
use std::{
    sync::{Arc, Condvar, Mutex, MutexGuard, TryLockError},
    thread::{self, JoinHandle},
};
use wishbone_cuda::{Failure, ResidentLocal};
use zerocopy::IntoBytes;

#[derive(Clone, Copy)]
enum Outcome {
    Success,
    Busy,
    Arithmetic(Reason, usize),
    Device,
}
enum Phase {
    Starting,
    Idle,
    Run,
    Done(Outcome),
    Stop,
}

// The worker owns the slot while CUDA runs. For a full readback the caller
// swaps the entire allocation on success. Selected reads stay in the slot.
struct Slot<D: Domain, T: DType> {
    phase: Phase,
    data: Allocation<Scalar<D, T>>,
    dirty: Allocation<u8>,
    // Scan only the span of modified components, never the full tensor for
    // a single changed boundary value. An empty span is 0..0.
    first: usize,
    end: usize,
    observations: Option<Allocation<usize>>,
}

impl<D: Domain, T: DType> Slot<D, T> {
    fn advance(&mut self, local: &mut ResidentLocal) -> Outcome {
        let result = local.advance(
            self.data.as_mut_bytes(),
            &self.dirty[..self.end],
            self.first,
            self.observations.as_deref(),
        );
        match result {
            Ok(()) => {
                self.dirty[self.first..self.end].fill(0);
                self.first = 0;
                self.end = 0;
                Outcome::Success
            }
            Err(Failure::Arithmetic { index, code }) if index < self.data.len() => {
                Outcome::Arithmetic(
                    match code {
                        2 => Reason::DivisionByZero,
                        6 => Reason::UndefinedProduct,
                        _ => Reason::Overflow,
                    },
                    index,
                )
            }
            Err(_) => Outcome::Device,
        }
    }
}
struct Exchange<D: Domain, T: DType> {
    slot: Mutex<Slot<D, T>>,
    work: Condvar,
    changed: Condvar,
}

/// Own the worker until teardown so a task cannot relinquish a live GPU grant.
pub(in crate::realtime) struct Worker<D: Domain, T: DType> {
    shared: Arc<Exchange<D, T>>,
    thread: Option<JoinHandle<ResidentLocal>>,
    pending: bool,
    failed: bool,
}

impl<D: Domain, T: DType> Worker<D, T> {
    pub(in crate::realtime) fn new(
        mut local: ResidentLocal,
        data: Allocation<Scalar<D, T>>,
    ) -> crate::Result<Self> {
        let runtime = Runtime::active()?;
        let shared = Arc::new(Exchange {
            slot: Mutex::new(Slot {
                phase: Phase::Starting,
                first: 0,
                end: 0,
                dirty: Allocation::filled(data.len(), 0)?,
                data,
                observations: None,
            }),
            work: Condvar::new(),
            changed: Condvar::new(),
        });
        let exchange = shared.clone();
        let thread = thread::Builder::new()
            .name("wishbone-cuda-step".into())
            .spawn(move || {
                let mut slot = exchange.slot.lock().unwrap();
                slot.phase = Phase::Idle;
                exchange.changed.notify_one();
                loop {
                    slot = exchange
                        .work
                        .wait_while(slot, |s| !matches!(s.phase, Phase::Run | Phase::Stop))
                        .unwrap();
                    if matches!(slot.phase, Phase::Stop) {
                        break;
                    }
                    // Never queue behind an ordinary computation holding the only
                    // permit, which could itself be awaiting this result.
                    let outcome = std::panic::catch_unwind(std::panic::AssertUnwindSafe(|| {
                        let _permit = match runtime.workers.as_ref() {
                            None => None,
                            Some(pool) => match pool.try_realtime() {
                                Some(p) => Some(p),
                                None => return Outcome::Busy,
                            },
                        };
                        slot.advance(&mut local)
                    }))
                    .unwrap_or(Outcome::Device);
                    slot.phase = Phase::Done(outcome);
                    exchange.changed.notify_one();
                }
                local
            })
            .map_err(|_| Error::capacity("prepare_realtime"))?;
        // Complete the handoff before exposing even the first try-lock.
        drop(
            shared
                .changed
                .wait_while(shared.slot.lock().unwrap(), |s| {
                    matches!(s.phase, Phase::Starting)
                })
                .unwrap(),
        );
        Ok(Self {
            shared,
            thread: Some(thread),
            pending: false,
            failed: false,
        })
    }

    pub(in crate::realtime) fn pending(&self) -> bool {
        self.pending
    }

    fn idle<const N: usize>(&self) -> Result<MutexGuard<'_, Slot<D, T>>, StepError<N>> {
        if self.failed {
            return Err(StepError::Device);
        }
        if self.pending {
            return Err(StepError::Busy);
        }
        self.shared.slot.try_lock().map_err(|e| match e {
            TryLockError::WouldBlock => StepError::Busy,
            TryLockError::Poisoned(_) => StepError::Device,
        })
    }

    pub(super) fn submit<const N: usize>(&mut self) -> Result<(), StepError<N>> {
        self.idle()?.phase = Phase::Run;
        self.pending = true;
        self.shared.work.notify_one();
        Ok(())
    }

    pub(super) fn complete<const N: usize>(
        &mut self,
        wait: bool,
        current: &mut Allocation<Scalar<D, T>>,
        coordinate: impl FnOnce(usize) -> [usize; N],
    ) -> Result<Completion, StepError<N>> {
        if !self.pending {
            return Err(StepError::NoSubmission);
        }
        let mut slot = if wait {
            let guard = self.shared.slot.lock().map_err(|_| StepError::Device)?;
            self.shared
                .changed
                .wait_while(guard, |s| matches!(s.phase, Phase::Run))
                .map_err(|_| StepError::Device)?
        } else {
            match self.shared.slot.try_lock() {
                Ok(g) => g,
                Err(TryLockError::WouldBlock) => return Ok(Completion::Pending),
                Err(TryLockError::Poisoned(_)) => return Err(StepError::Device),
            }
        };
        let Phase::Done(outcome) = slot.phase else {
            return Ok(Completion::Pending);
        };
        self.pending = false;
        slot.phase = Phase::Idle;
        match outcome {
            Outcome::Success => {
                if slot.observations.is_none() {
                    std::mem::swap(current, &mut slot.data);
                }
                Ok(Completion::Complete)
            }
            Outcome::Busy => Err(StepError::Busy),
            Outcome::Arithmetic(reason, index) => Err(StepError::Arithmetic {
                reason,
                coordinate: coordinate(index),
            }),
            Outcome::Device => {
                self.failed = true;
                Err(StepError::Device)
            }
        }
    }

    pub(in crate::realtime) fn write<const N: usize>(
        &self,
        i: usize,
        value: Scalar<D, T>,
    ) -> Result<(), StepError<N>> {
        let mut slot = self.idle()?;
        slot.data[i] = value;
        slot.dirty[i] = 1;
        slot.first = if slot.end == 0 { i } else { slot.first.min(i) };
        slot.end = slot.end.max(i + 1);
        Ok(())
    }

    pub(super) fn observe<const N: usize>(
        &self,
        positions: Allocation<usize>,
        input: &[Scalar<D, T>],
    ) -> Result<(), StepError<N>> {
        let mut slot = self.idle()?;
        for &i in positions.iter() {
            slot.data[i] = input[i];
        }
        slot.observations = Some(positions);
        Ok(())
    }

    pub(super) fn read<const N: usize>(
        &self,
        i: usize,
        c: [usize; N],
    ) -> Result<Scalar<D, T>, StepError<N>> {
        let slot = self.idle()?;
        if !slot
            .observations
            .as_ref()
            .is_some_and(|p| p.binary_search(&i).is_ok())
        {
            return Err(StepError::Unobserved(c));
        }
        Ok(slot.data[i])
    }

    // Only explicit finalization or Drop can wait for shutdown.
    fn stop(&mut self) -> Option<ResidentLocal> {
        let thread = self.thread.take()?;
        self.shared
            .slot
            .lock()
            .unwrap_or_else(|e| e.into_inner())
            .phase = Phase::Stop;
        self.shared.work.notify_one();
        thread.join().ok()
    }

    pub(super) fn download<const N: usize>(
        &mut self,
        current: &mut Allocation<Scalar<D, T>>,
    ) -> Result<(), StepError<N>> {
        if self.failed {
            return Err(StepError::Device);
        }
        let local = self.stop().ok_or(StepError::Device)?;
        let mut slot = self.shared.slot.lock().map_err(|_| StepError::Device)?;
        let Slot {
            data,
            dirty,
            first,
            end,
            ..
        } = &mut *slot;
        local
            .download(data.as_mut_bytes(), &dirty[..*end], *first)
            .map_err(|_| StepError::Device)?;
        std::mem::swap(current, data);
        Ok(())
    }
}

impl<D: Domain, T: DType> Drop for Worker<D, T> {
    fn drop(&mut self) {
        self.stop();
    }
}
