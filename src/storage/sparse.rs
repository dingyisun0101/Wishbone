//! Reclaimable compressed rows for repeated products in either orientation.
//! The canonical exceptions remain the source of truth after every edit.
use crate::{
    Result, Runtime,
    memory::{Allocation, Cached, PlanSlot},
};
use std::{
    ops::{Deref, DerefMut},
    sync::{Arc, OnceLock},
};

#[derive(Debug)]
pub(crate) struct Entries<V: Send + 'static> {
    data: Allocation<(usize, V)>,
    finite: OnceLock<bool>,
    // Shape, direction and generation must match to amortize conversion.
    uses: [std::sync::atomic::AtomicU64; 2],
    rows: [OnceLock<Arc<PlanSlot<Rows<V>>>>; 2],
}

#[derive(Debug)]
pub(crate) struct Rows<V> {
    pub(crate) offsets: Vec<i32>,
    pub(crate) columns: Vec<i32>,
    pub(crate) values: Vec<V>,
    stencil: OnceLock<Option<std::ops::Range<usize>>>,
}

impl<V> Rows<V> {
    pub(crate) const MAX_WEIGHTS: usize = 16;
}

impl<D: crate::Domain, T: crate::DType> Rows<crate::Scalar<D, T>> {
    /// Find the maximal interval through the middle row with identical
    /// weights and column displacements. Only the bounds are retained.
    /// A different orientation has its own rows and its own validation.
    pub(crate) fn stencil(&self) -> Option<std::ops::Range<usize>> {
        self.stencil
            .get_or_init(|| {
                let n = self.offsets.len() - 1;
                if n < 4096 {
                    return None;
                }
                let center = n / 2;
                let start = self.offsets[center] as usize;
                let width = self.offsets[center + 1] as usize - start;
                if !(1..=Self::MAX_WEIGHTS).contains(&width) {
                    return None;
                }
                let same = |row: usize| {
                    let p = self.offsets[row] as usize;
                    self.offsets[row + 1] as usize - p == width
                        && (0..width).all(|i| {
                            self.columns[p + i] - row as i32
                                == self.columns[start + i] - center as i32
                                && self.values[p + i].same_bits(&self.values[start + i])
                        })
                };
                let mut first = center;
                let mut end = center + 1;
                while first > 0 && same(first - 1) {
                    first -= 1;
                }
                while end < n && same(end) {
                    end += 1;
                }
                (end - first >= n / 2).then_some(first..end)
            })
            .clone()
    }
}

impl<D: crate::Domain, T: crate::DType> Entries<crate::Scalar<D, T>> {
    /// A cached certificate for kernels which omit logical zeros.
    pub(crate) fn all_finite(&self) -> bool {
        *self
            .finite
            .get_or_init(|| self.iter().all(|(_, x)| x.finite()))
    }
}
impl<V: Send + 'static> Entries<V> {
    pub(crate) fn new(data: Vec<(usize, V)>) -> Result<Self> {
        Ok(Self::allocated(Allocation::from_vec(data)?))
    }
    pub(crate) fn allocated(data: Allocation<(usize, V)>) -> Self {
        Self {
            data,
            uses: Default::default(),
            rows: Default::default(),
            finite: OnceLock::new(),
        }
    }

    pub(crate) fn index(&self, n: usize, k: usize, transposed: bool) -> Option<Arc<Cached<Rows<V>>>>
    where
        V: Send + Sync + 'static + Copy,
    {
        let nnz = self.data.len();
        // Avoid dense row tables for very sparse, very tall matrices.
        if nnz < 1024 || n > nnz.saturating_mul(4) || n.max(k).max(nnz) > i32::MAX as usize {
            return None;
        }
        let budget = &Runtime::active().ok()?.budget;
        let bytes = self.row_bytes(n)?;
        if nnz < 8192 {
            // Small operators begin in coordinate order. Estimate traffic for
            // reading the original list, writing CSR and rereading it per use.
            // A reshape changes the high word and starts a new series.
            use std::sync::atomic::Ordering::Relaxed;
            let key = (n as u64) << 32;
            let counter = &self.uses[usize::from(transposed)];
            let previous = counter
                .try_update(Relaxed, Relaxed, |old| {
                    Some(if old >> 32 == n as u64 {
                        key | u64::from((old as u32).saturating_add(1))
                    } else {
                        key | 1
                    })
                })
                .ok()?;
            let uses = if previous >> 32 == n as u64 {
                (previous as u32).saturating_add(1)
            } else {
                1
            };
            let original = size_of_val(&self.data[..]) as f64;
            let cost = crate::runtime::planning::Cost {
                setup: original + bytes as f64,
                step: bytes as f64,
            };
            if !cost.preferred(original, f64::from(uses.min(256))) {
                return None;
            }
        }
        let plan = self.rows[usize::from(transposed)]
            .get_or_init(PlanSlot::empty)
            .prepare(budget, bytes, n.checked_mul(size_of::<V>())?, || {
                self.pack(n, k, transposed)
            })?;
        // A reshape can keep the same allocation. For a fixed nonzero
        // element count the row count determines the column count.
        (plan.data.offsets.len() == n + 1).then_some(plan)
    }

    pub(crate) fn row_bytes(&self, n: usize) -> Option<usize> {
        n.checked_add(1)?
            .checked_mul(size_of::<i32>())?
            .checked_add(self.len().checked_mul(size_of::<i32>() + size_of::<V>())?)
    }

    #[cfg(feature = "cuda")]
    pub(crate) fn prepared(&self, n: usize, transposed: bool) -> Option<Arc<Cached<Rows<V>>>>
    where
        V: Send + Sync + 'static,
    {
        let plan = self.rows[usize::from(transposed)].get()?.current()?;
        (plan.data.offsets.len() == n + 1).then_some(plan)
    }

    /// Both CPU orientations and the CUDA adapter accept the same CSR.
    /// The caller reserves row_bytes before requesting the three arrays.
    pub(crate) fn pack(&self, n: usize, k: usize, transposed: bool) -> Option<Rows<V>>
    where
        V: Copy,
    {
        let nnz = self.data.len();
        if n == 0 || k == 0 || nnz == 0 || n.max(k).max(nnz) > i32::MAX as usize {
            return None;
        }
        let mut offsets = Vec::new();
        let mut columns = Vec::new();
        let mut values = Vec::new();
        offsets.try_reserve_exact(n + 1).ok()?;
        columns.try_reserve_exact(nnz).ok()?;
        values.try_reserve_exact(nnz).ok()?;
        offsets.resize(n + 1, 0i32);
        if transposed {
            for &(p, _) in self.data.iter() {
                offsets[p % n + 1] += 1;
            }
        } else {
            for &(p, v) in self.data.iter() {
                offsets[p / k + 1] += 1;
                columns.push((p % k) as i32);
                values.push(v);
            }
        }
        for i in 0..n {
            offsets[i + 1] += offsets[i];
        }
        if transposed {
            // Stable counting scatter preserves the logical summation order.
            columns.resize(nnz, 0);
            values.resize(nnz, self.data[0].1);
            for &(p, v) in self.data.iter() {
                let cursor = &mut offsets[p % n];
                columns[*cursor as usize] = (p / n) as i32;
                values[*cursor as usize] = v;
                *cursor += 1;
            }
            offsets.rotate_right(1);
            offsets[0] = 0;
        }
        Some(Rows {
            offsets,
            columns,
            values,
            stencil: Default::default(),
        })
    }
}

impl<V: Send + 'static> Deref for Entries<V> {
    type Target = Allocation<(usize, V)>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<V: Send + 'static> DerefMut for Entries<V> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.rows = Default::default();
        self.uses = Default::default();
        self.finite.take();
        &mut self.data
    }
}
