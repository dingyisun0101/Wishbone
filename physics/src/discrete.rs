//! Synchronous thresholds and sequential categorical sweeps.
use super::*;
use std::collections::BTreeSet;
use std::sync::Arc;
use wishbone::statistics::CountedAssignment;

/// How to aggregate the weights of active neighbors.
#[derive(Clone, Copy, Debug)]
pub enum Reduction {
    /// Sum the active contributions.
    Sum,
    /// Divide that sum by total degree including inactive neighbors.
    DegreeMean,
}
struct Graph<T: Precision> {
    edges: Vec<([usize; 2], Quantity<T>)>,
    thresholds: Vec<Quantity<T>>,
    mode: Reduction,
}
/// One synchronous threshold state on an undirected weighted graph.
pub struct Threshold<T: Precision> {
    graph: Arc<Graph<T>>,
    active: Vec<bool>,
    influence: Vec<Quantity<T>>,
}
impl<T: Precision> State for Threshold<T> {
    fn validate_successor(&self, next: &Self) -> Result<()> {
        require(
            Arc::ptr_eq(&self.graph, &next.graph),
            "threshold graph mismatch",
        )
    }
}
impl<T: Precision> Threshold<T> {
    /// Create from one-based unordered edges. Reject loops and repeated pairs.
    pub fn new(
        active: Vec<bool>,
        thresholds: Vec<Quantity<T>>,
        edges: Vec<([usize; 2], Quantity<T>)>,
        mode: Reduction,
    ) -> Result<Self> {
        require(
            !active.is_empty() && active.len() == thresholds.len(),
            "threshold count",
        )?;
        let mut seen = BTreeSet::new();
        for &t in &thresholds {
            finite(t)?;
        }
        for &(edge, w) in &edges {
            let (i, j) = endpoints(edge, active.len())?;
            require(seen.insert((i.min(j), i.max(j))), "duplicate edge")?;
            finite(w)?;
        }
        Self::build(
            Arc::new(Graph {
                edges,
                thresholds,
                mode,
            }),
            active,
        )
    }
    fn build(graph: Arc<Graph<T>>, active: Vec<bool>) -> Result<Self> {
        let mut influence = vec![zero(); active.len()];
        let mut degrees = vec![0; active.len()];
        for &([a, b], w) in &graph.edges {
            for (i, j) in [(a - 1, b - 1), (b - 1, a - 1)] {
                degrees[i] += 1;
                if active[j] {
                    influence[i] = add(influence[i], w)?
                }
            }
        }
        if matches!(graph.mode, Reduction::DegreeMean) {
            for (x, n) in influence.iter_mut().zip(degrees) {
                if n != 0 {
                    *x = div(*x, count(n)?)?
                }
            }
        }
        Ok(Self {
            graph,
            active,
            influence,
        })
    }
    /// Activity and the corresponding influence in node order.
    pub fn fields(&self) -> (&[bool], &[Quantity<T>]) {
        (&self.active, &self.influence)
    }
    /// Compare each old influence strictly against its own threshold, then recompute all influences.
    pub fn advance(&self) -> Result<Self> {
        let active = self
            .influence
            .iter()
            .zip(&self.graph.thresholds)
            .map(|(y, t)| Ok(y.numeric_order(t)?.is_gt()))
            .collect::<Result<Vec<_>>>()?;
        Self::build(self.graph.clone(), active)
    }
}
/// Population of named categories with exact U64 frequencies and a sweep clock.
pub struct Categorical {
    labels: CountedAssignment<U64, 1>,
    step: u64,
    changes: usize,
}
impl State for Categorical {
    fn validate_successor(&self, next: &Self) -> Result<()> {
        require(
            self.labels.assignments().assignment_axes()
                == next.labels.assignments().assignment_axes(),
            "changed label axes",
        )?;
        require(
            self.step.checked_add(1) == Some(next.step),
            "nonconsecutive sweep",
        )
    }
}
impl Categorical {
    /// Bind a fully populated assignment and its initial sweep number.
    pub fn new(labels: Family<Index, 1>, step: u64) -> Result<Self> {
        Ok(Self {
            labels: CountedAssignment::new(labels, U64, [1])?,
            step,
            changes: 0,
        })
    }
    /// Current assignment with its maintained histogram.
    pub fn population(&self) -> &CountedAssignment<U64, 1> {
        &self.labels
    }
    /// Current sweep number and number of effective replacements in the last sweep.
    pub fn clock(&self) -> (u64, usize) {
        (self.step, self.changes)
    }
}

/// A categorical update at one-based flat site positions.
pub enum Change {
    /// Replace the category at a site by an explicit identity.
    Assign {
        /// Site to change.
        site: usize,
        /// Category from the existing support.
        label: Index,
    },
    /// Read the current category from another site in the same population.
    Copy {
        /// Site supplying the category.
        source: usize,
        /// Site to change.
        destination: usize,
    },
}

struct Journal<'a> {
    labels: &'a mut CountedAssignment<U64, 1>,
    undo: Vec<(usize, Index)>,
}
impl Drop for Journal<'_> {
    fn drop(&mut self) {
        for (site, label) in self.undo.drain(..).rev() {
            self.labels
                .replace_member(Flat(site), &label)
                .expect("validated site and unchanged support");
        }
    }
}

impl wishbone::types::Sweep for Categorical {
    type Population = CountedAssignment<U64, 1>;
    type Change = Change;
    fn independent(&self) -> Result<Self> {
        Ok(Self {
            labels: (&self.labels).result_in(NEW_OBJ).convert(U64)?.finish(),
            step: self.step,
            changes: self.changes,
        })
    }
    fn apply_sweep(
        &mut self,
        mut propose: impl FnMut(&Self::Population, u64) -> Result<Option<Change>>,
    ) -> Result<()> {
        let step = self
            .step
            .checked_add(1)
            .ok_or_else(|| invalid("sweep clock overflow"))?;
        let mut journal = Journal {
            labels: &mut self.labels,
            undo: Vec::new(),
        };
        while let Some(change) = propose(journal.labels, self.step)? {
            journal
                .undo
                .try_reserve(1)
                .map_err(|_| invalid("insufficient sweep journal capacity"))?;
            let (site, replacement) = match change {
                Change::Assign { site, label } => {
                    (site, journal.labels.replace_member(Flat(site), &label)?)
                }
                Change::Copy {
                    source,
                    destination,
                } => (
                    destination,
                    journal
                        .labels
                        .copy_member(Flat(source), Flat(destination))?,
                ),
            };
            if let Some(r) = replacement {
                journal.undo.push((site, r.previous));
            }
        }
        self.changes = journal.undo.len();
        self.step = step;
        journal.undo.clear();
        Ok(())
    }
}

use wishbone::serialization::*;

impl Categorical {
    /// Serialize the assignments and both counters. Rebuild the histogram on restore.
    pub fn checkpoint(&self) -> Result<Snapshot> {
        Dataset::new(
            [("labels", self.labels.assignments())],
            Metadata::from([
                ("categorical-0.0.1".into(), self.step.to_string()),
                ("changes".into(), self.changes.to_string()),
            ]),
        )?
        .serialize(Purpose::CHECKPOINT)
    }
    /// Restore the assignment and recompute exact per-label counts.
    pub fn restore(snapshot: &Snapshot) -> Result<Self> {
        let mut data = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
        let header = snapshot.describe();
        require(
            header.purpose == Purpose::CHECKPOINT,
            "expected categorical checkpoint",
        )?;
        let step = header
            .metadata
            .get("categorical-0.0.1")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| invalid("invalid sweep clock"))?;
        let mut state = Self::new(data.take("labels")?, step)?;
        state.changes = header
            .metadata
            .get("changes")
            .and_then(|s| s.parse().ok())
            .ok_or_else(|| invalid("invalid sweep changes"))?;
        Ok(state)
    }
}
impl<T: Precision> Threshold<T> {
    /// Serialize the activity, thresholds and ordered weighted graph.
    pub fn checkpoint(&self) -> Result<Snapshot> {
        let active = Vector::<Real, U8>::new(
            Axis::new(self.active.len(), None),
            Values(
                self.active
                    .iter()
                    .map(|&v| if v { one::<U8>() } else { zero() })
                    .collect::<Vec<_>>(),
            ),
        )?;
        let t = Vector::<Real, T>::new(
            Axis::new(self.active.len(), None),
            Values(self.graph.thresholds.clone()),
        )?;
        let (e, w): (Vec<_>, Vec<_>) = self.graph.edges.iter().copied().unzip();
        let weights = Vector::<Real, T>::new(Axis::new(e.len(), None), Values(w))?;
        let graph = serde_json::to_string(&(matches!(self.graph.mode, Reduction::DegreeMean), e))
            .map_err(|_| invalid("invalid graph"))?;
        Dataset::new(
            [
                ("activity", &active),
                ("thresholds", &t),
                ("weights", &weights),
            ],
            Metadata::from([("threshold-0.0.1".into(), graph)]),
        )?
        .serialize(Purpose::CHECKPOINT)
    }
    /// Restore the graph and recompute the influence on every site.
    pub fn restore(snapshot: &Snapshot) -> Result<Self> {
        let mut data = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
        let header = snapshot.describe();
        require(
            header.purpose == Purpose::CHECKPOINT,
            "expected threshold checkpoint",
        )?;
        let graph = header
            .metadata
            .get("threshold-0.0.1")
            .ok_or_else(|| invalid("invalid threshold schema"))?;
        let (mean, edges): (bool, Vec<[usize; 2]>) =
            serde_json::from_str(graph).map_err(|_| invalid("invalid graph"))?;
        let a = data.take::<Vector<Real, U8>>("activity")?;
        let t = data.take::<Vector<Real, T>>("thresholds")?;
        let w = data.take::<Vector<Real, T>>("weights")?;
        let n = a.describe().shape[0];
        require(
            t.describe().shape == [n] && w.describe().shape == [edges.len()],
            "graph dimensions",
        )?;
        let mut active = Vec::with_capacity(n);
        let mut thresholds = Vec::with_capacity(n);
        for i in 1..=n {
            let code = a.read_component(Flat(i))?;
            require(code == zero() || code == one(), "invalid activity")?;
            active.push(code == one());
            thresholds.push(t.read_component(Flat(i))?);
        }
        let weights = edges
            .into_iter()
            .enumerate()
            .map(|(k, e)| Ok((e, w.read_component(Flat(k + 1))?)))
            .collect::<Result<Vec<_>>>()?;
        Self::new(
            active,
            thresholds,
            weights,
            if mean {
                Reduction::DegreeMean
            } else {
                Reduction::Sum
            },
        )
    }
}
