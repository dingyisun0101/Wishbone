//! Reuse exact-size CUDA host outputs. A checked-out result is a live
//! allocation, including through snapshots. Only idle pages are reclaimable.
use super::*;
use wishbone_cuda::{HostBlock, Pinned, Target};
use zerocopy::{FromBytes, Immutable, IntoBytes};

const MIN: usize = 64 << 10;
const RETAIN: usize = 4;
const POOL_LIMIT: usize = 64 << 20;
const MAX: usize = POOL_LIMIT / RETAIN;

#[derive(Debug, Default)]
pub(super) struct Pool {
    total: usize,
    idle: Vec<(usize, HostBlock)>,
}

impl State {
    /// No bound driver call acquires the Wishbone budget lock. Freeing
    /// cached pages here cannot wait for a budget holder in the engine.
    pub(super) fn release_pages(&mut self) {
        for (_, block) in self.pages.idle.drain(..) {
            self.workspace -= block.bytes();
            self.pages.total -= block.bytes();
        }
    }
    fn release_oldest(&mut self) {
        let (_, block) = self.pages.idle.remove(0);
        self.workspace -= block.bytes();
        self.pages.total -= block.bytes();
    }
    fn pin_limit(&self) -> usize {
        (self.limit / 8).min(POOL_LIMIT)
    }
}

#[derive(Debug)]
pub(super) struct Loan<T> {
    budget: Arc<Budget>,
    device: usize,
    bytes: usize,
    data: Option<Pinned<T>>,
}

impl<T> Drop for Loan<T> {
    fn drop(&mut self) {
        let mut state = self.budget.state.lock().unwrap();
        state.live -= self.bytes;
        if state.pages.total <= state.pin_limit()
            && let Some(data) = self.data.take()
        {
            if state.pages.idle.len() == RETAIN {
                state.release_oldest();
            }
            state.workspace += self.bytes;
            state.pages.idle.push((self.device, data.recycle()));
        } else {
            self.data.take();
            state.pages.total -= self.bytes;
        }
        self.budget.changed.notify_all();
    }
}
impl<T> Loan<T> {
    pub(super) fn values(&self) -> &[T] {
        self.data.as_deref().expect("allocated result")
    }
    pub(super) fn values_mut(&mut self) -> &mut [T] {
        self.data.as_deref_mut().expect("allocated result")
    }

    fn reserve(
        budget: &Arc<Budget>,
        device: usize,
        bytes: usize,
        scalar: bool,
    ) -> Option<(Self, Option<HostBlock>)> {
        // A single scalar can avoid an explicit device-to-host transfer.
        // Ordinary array downloads still need to amortize page locking.
        if !(MIN..=MAX).contains(&bytes) && !(scalar && matches!(bytes, 4 | 8 | 16)) {
            return None;
        }
        let mut s = budget.state.lock().unwrap();
        let slot = s
            .pages
            .idle
            .iter()
            .position(|(gpu, block)| *gpu == device && block.bytes() == bytes);
        let reused = if let Some(i) = slot {
            s.workspace -= bytes;
            Some(s.pages.idle.remove(i).1)
        } else {
            if bytes > s.pin_limit() {
                return None;
            }
            while !s.pages.idle.is_empty()
                && (s.pages.total + bytes > s.pin_limit() || bytes > s.limit - s.live - s.workspace)
            {
                s.release_oldest();
                budget.changed.notify_all();
            }
            if s.pages.total + bytes > s.pin_limit() || bytes > s.limit - s.live - s.workspace {
                return None;
            }
            s.pages.total += bytes;
            None
        };
        s.live += bytes;
        s.peak = s.peak.max(s.live + s.workspace);
        RESERVED.set(RESERVED.get() + bytes as u128);
        Some((
            Self {
                budget: budget.clone(),
                device,
                bytes,
                data: None,
            },
            reused,
        ))
    }
}

impl<T: FromBytes + IntoBytes + Immutable + Copy + Send + 'static> Allocation<T> {
    /// Reserve the final output before submitting numerical work. A failed
    /// optional pin can use normal host RAM on the same GPU.
    pub(crate) fn try_pinned(
        device: usize,
        n: usize,
        scalar: bool,
        allocate: impl FnOnce(usize) -> Result<Option<HostBlock>>,
    ) -> Result<Option<Self>> {
        let bytes = n
            .checked_mul(size_of::<T>())
            .ok_or_else(|| Error::capacity("download"))?;
        let budget = &Runtime::active()?.budget;
        if let Some((mut loan, reused)) = Loan::reserve(budget, device, bytes, scalar && n == 1) {
            let block = match reused {
                Some(block) => Some(block),
                None => allocate(bytes)?,
            };
            if let Some(block) = block {
                if block.bytes() != bytes {
                    return Err(Error::capacity("download"));
                }
                loan.data = Some(block.typed().map_err(|_| Error::capacity("download"))?);
                return Ok(Some(Self::new(Payload::Locked(Box::new(loan)))));
            }
        }
        Ok(None)
    }
    pub(crate) fn destination(&mut self, n: usize) -> Target<'_, T> {
        self.invalidate();
        match &mut self.data {
            Payload::Vector { data, .. } => Target::Regular(data, n),
            Payload::Locked(loan) => Target::Locked(loan.data.as_mut().expect("allocated result")),
        }
    }
    pub(crate) fn received(&mut self, token: Arc<()>) {
        self.generation = std::sync::OnceLock::from(token);
    }
}
