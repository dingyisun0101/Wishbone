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
pub(crate) struct Entries<V> {
    data: Allocation<(usize, V)>,
    rows: [OnceLock<Arc<PlanSlot<Rows<V>>>>; 2],
}

#[derive(Debug)]
pub(crate) struct Rows<V> {
    pub(crate) offsets: Vec<i32>,
    pub(crate) columns: Vec<i32>,
    pub(crate) values: Vec<V>,
}

impl<V> Entries<V> {
    pub(crate) fn new(data: Vec<(usize, V)>) -> Result<Self> {
        Ok(Self {
            data: Allocation::from_vec(data)?,
            rows: Default::default(),
        })
    }

    pub(crate) fn index(&self, n: usize, k: usize, transposed: bool) -> Option<Arc<Cached<Rows<V>>>>
    where
        V: Send + Sync + 'static + Copy,
    {
        let nnz = self.data.len();
        // Avoid dense row tables for very sparse, very tall matrices.
        if nnz < 8192 || n > nnz.saturating_mul(4) || n.max(k).max(nnz) > i32::MAX as usize {
            return None;
        }
        let budget = &Runtime::current().ok()?.budget;
        let bytes = self.row_bytes(n)?;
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
        })
    }
}

impl<V> Deref for Entries<V> {
    type Target = Allocation<(usize, V)>;
    fn deref(&self) -> &Self::Target {
        &self.data
    }
}

impl<V> DerefMut for Entries<V> {
    fn deref_mut(&mut self) -> &mut Self::Target {
        self.rows = Default::default();
        &mut self.data
    }
}
