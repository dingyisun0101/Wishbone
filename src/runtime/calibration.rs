//! Compare caller-declared concrete alternatives over a whole study.
//! The caller is responsible for scientific equivalence of alternatives.
use crate::{Category, Error, Reason, Result, Runtime};
use std::time::{Duration, Instant};

/// One eligible implementation. Provide comparable costs per case when known.
pub struct Alternative<'a, K> {
    /// Stable user-defined identifier, including dtype and execution placement.
    pub key: K,
    /// Greater priority wins before comparing time.
    pub priority: u32,
    /// One cost per case. None requests a common trial for all surviving alternatives.
    pub projection: Option<&'a [Cost]>,
}
/// Costs per instance of the same workload.
#[derive(Debug, Clone, Copy)]
pub struct Cost {
    /// Paid once for each case.
    pub setup: Duration,
    /// Paid for each complete step, including the requested observation cadence.
    pub step: Duration,
}
/// Upper limits for setup measurements. An executing callback cannot be interrupted.
pub struct Calibration {
    /// Number of measured batches per case and alternative.
    pub repeats: usize,
    /// Steps in each measured batch.
    pub steps: usize,
    /// Wall time across all alternatives and cases.
    pub deadline: Duration,
}
/// Evidence used to select an alternative, in declaration order.
#[derive(Debug)]
pub struct SweepChoice<K> {
    /// Selected concrete implementation, frozen for the full sweep.
    pub chosen: K,
    /// Aggregate projected time for each contender. Empty for a sole feasible choice.
    pub costs: Vec<(K, Duration)>,
    /// Whether a common measurement replaced supplied projections.
    pub measured: bool,
}
fn invalid(message: &'static str) -> Error {
    Error::new(
        "select_alternative",
        Category::Configuration,
        Reason::InvalidPolicy,
        message,
    )
}
impl Calibration {
    /// Select once for all declared cases. Input alternatives must meet every hard
    /// requirement. Case positions start at one. Fresh fixtures own their state and
    /// seeds. A missing estimate causes every leading alternative to be measured.
    pub fn select_alternative<K: Copy + Eq, F: FnMut() -> Result<()>>(
        &self,
        choices: &[Alternative<'_, K>],
        lengths: &[u64],
        mut fixture: impl FnMut(K, usize) -> Result<F>,
    ) -> Result<SweepChoice<K>> {
        Runtime::active()?;
        let priority = choices
            .iter()
            .map(|x| x.priority)
            .max()
            .ok_or_else(|| invalid("empty choice set"))?;
        if lengths.is_empty()
            || lengths.contains(&0)
            || choices
                .iter()
                .enumerate()
                .any(|(i, x)| choices[..i].iter().any(|y| x.key == y.key))
        {
            return Err(invalid("empty case or duplicate alternative"));
        }
        let active: Vec<_> = choices.iter().filter(|x| x.priority == priority).collect();
        if active.len() == 1 {
            return Ok(SweepChoice {
                chosen: active[0].key,
                costs: vec![],
                measured: false,
            });
        }
        let measured = active.iter().any(|x| x.projection.is_none());
        let start = Instant::now();
        let check = || {
            if start.elapsed() >= self.deadline {
                Err(invalid("calibration deadline exceeded"))
            } else {
                Ok(())
            }
        };
        if measured && (self.repeats == 0 || self.steps == 0) {
            return Err(invalid("empty calibration batch"));
        }
        let mut costs = Vec::new();
        for x in active {
            let mut ns = 0_u128;
            for (i, &length) in lengths.iter().enumerate() {
                let overflow = || invalid("projected time overflow");
                let total = |cost: Cost| {
                    cost.step
                        .as_nanos()
                        .checked_mul(u128::from(length))
                        .and_then(|v| v.checked_add(cost.setup.as_nanos()))
                        .ok_or_else(overflow)
                };
                let cost = if measured {
                    let mut trials = crate::storage::buffer(self.repeats)?;
                    for _ in 0..self.repeats {
                        check()?;
                        let build = Instant::now();
                        let mut step = fixture(x.key, i + 1)?;
                        let setup = build.elapsed();
                        check()?;
                        step()?;
                        check()?;
                        let batch = Instant::now();
                        for _ in 0..self.steps {
                            step()?;
                            check()?;
                        }
                        let elapsed = batch.elapsed().as_nanos();
                        let run = elapsed
                            .checked_mul(u128::from(length))
                            .ok_or_else(overflow)?
                            / self.steps as u128;
                        trials.push(run.checked_add(setup.as_nanos()).ok_or_else(overflow)?);
                    }
                    trials.sort_unstable();
                    trials[self.repeats / 2]
                } else {
                    let p = x.projection.unwrap();
                    if p.len() != lengths.len() {
                        return Err(invalid("one projection per case required"));
                    }
                    total(p[i])?
                };
                ns = ns.checked_add(cost).ok_or_else(overflow)?;
            }
            let seconds =
                u64::try_from(ns / 1_000_000_000).map_err(|_| invalid("duration overflow"))?;
            costs.push((x.key, Duration::new(seconds, (ns % 1_000_000_000) as u32)));
        }
        let chosen = costs.iter().min_by_key(|x| x.1).unwrap().0;
        Ok(SweepChoice {
            chosen,
            costs,
            measured,
        })
    }
}
