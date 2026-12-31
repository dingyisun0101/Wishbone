//! One in-flight trial per plan. No dispatch holds a profile lock.
use super::{Owner, observing, trial};
use std::{
    sync::Mutex,
    time::{Duration, Instant},
};

#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub(crate) struct Key {
    pub dtype: &'static str,
    pub operation: &'static str,
    pub components: usize,
    pub entries: usize,
    pub scalar: bool,
    pub threads: usize,
}
#[derive(Debug, Default)]
pub(crate) struct Profiles(Mutex<Vec<(Key, Profile)>>);
#[derive(Debug, Default)]
struct Profile {
    observed: u8,
    best: Duration,
    budget: Duration,
    spent: Duration,
    outstanding: Duration,
    trials: u8,
    wins: u8,
    settled: Option<bool>,
}
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
enum Run {
    Baseline,
    Trial,
    Reuse(bool),
}
impl Profile {
    fn admit(&mut self, estimate: Duration) -> Run {
        if let Some(plan) = self.settled {
            return Run::Reuse(plan);
        }
        if self.observed < 8 {
            return Run::Baseline;
        }
        if !self.outstanding.is_zero() {
            return Run::Reuse(false);
        }
        if self.trials >= 2
            || estimate.is_zero()
            || self.spent.saturating_add(estimate) > self.budget
        {
            self.settled = Some(false);
            return Run::Reuse(false);
        }
        self.trials += 1;
        self.outstanding = estimate;
        Run::Trial
    }
    fn complete(&mut self, run: Run, elapsed: Duration, ok: bool) -> Duration {
        if run == Run::Baseline && ok && self.observed < 8 {
            self.best = if self.observed == 0 {
                elapsed
            } else {
                self.best.min(elapsed)
            };
            self.observed += 1;
            if self.observed == 8 {
                self.budget = self.best.saturating_mul(2)
            }
        }
        if run != Run::Trial {
            return Duration::ZERO;
        }
        self.outstanding = Duration::ZERO;
        let extra = elapsed.saturating_sub(self.best);
        self.spent = self.spent.saturating_add(extra);
        #[cfg(wishbone_measure)]
        crate::measurement::overrun(self.spent.saturating_sub(self.budget));
        // Two clear wins against the fastest baseline. A failure or
        // an inconclusive measurement cannot replace a stable kernel.
        if ok && elapsed.as_nanos() * 100 < self.best.as_nanos() * 85 {
            self.wins += 1
        }
        if !ok || self.spent >= self.budget || self.trials == 2 {
            self.settled = Some(self.wins == 2)
        }
        extra
    }
}

/// Only contiguous, exclusive, validated floating point writes reach this
/// choice. Both schedules execute the same component kernel.
pub(crate) fn execute<R>(
    owner: &Owner,
    key: Key,
    work: impl FnOnce(bool) -> crate::Result<R>,
) -> crate::Result<R> {
    if !observing()
        || key.threads < 2
        || !(32768..=262144).contains(&key.entries)
        || crate::Runtime::current()?.bitwise_policy()
        || fixed()
    {
        return work(false);
    }
    let profiles = owner.profiles();
    let (i, run) = {
        let mut list = profiles.0.lock().unwrap();
        let i = match list.iter().position(|(k, _)| *k == key) {
            Some(i) => i,
            None if list.len() < 16 => {
                let i = list.len();
                list.push((key, Profile::default()));
                i
            }
            None => {
                drop(list);
                return work(false);
            }
        };
        let p = &mut list[i].1;
        let estimate = p.best;
        (i, p.admit(estimate))
    };
    if let Run::Reuse(serial) = run {
        return work(serial);
    }
    let start = Instant::now();
    let result = work(run == Run::Trial);
    let elapsed = start.elapsed();
    let extra = profiles.0.lock().unwrap()[i]
        .1
        .complete(run, elapsed, result.is_ok());
    if run == Run::Trial {
        trial(extra)
    }
    result
}
fn fixed() -> bool {
    #[cfg(wishbone_measure)]
    {
        static CONTROL: std::sync::OnceLock<bool> = std::sync::OnceLock::new();
        *CONTROL.get_or_init(|| {
            matches!(
                std::env::var("WB_CONTROL").as_deref(),
                Ok("fixed" | "direct")
            )
        })
    }
    #[cfg(not(wishbone_measure))]
    false
}

#[cfg(test)]
mod tests {
    use super::*;
    fn us(n: u64) -> Duration {
        Duration::from_micros(n)
    }
    fn profile() -> Profile {
        Profile {
            observed: 8,
            best: us(30),
            budget: us(10),
            ..Default::default()
        }
    }
    #[test]
    fn reservations_overruns_and_exhaustion() {
        let mut p = profile();
        assert_eq!(p.admit(us(6)), Run::Trial);
        assert_eq!(p.admit(us(6)), Run::Reuse(false));
        assert_eq!(p.complete(Run::Trial, us(42), true), us(12));
        assert_eq!(p.admit(us(1)), Run::Reuse(false));
        assert_eq!(p.spent, us(12));
        for (times, chosen) in [([20, 21], true), ([29, 31], false), ([15, 31], false)] {
            let mut p = profile();
            for t in times {
                let run = p.admit(us(4));
                assert_eq!(run, Run::Trial);
                p.complete(run, us(t), true);
            }
            for _ in 0..50 {
                assert_eq!(p.admit(us(1)), Run::Reuse(chosen))
            }
        }
    }
    #[test]
    fn failure_consumes_the_trial() {
        let mut p = profile();
        let run = p.admit(us(4));
        p.complete(run, us(12), false);
        assert_eq!(p.admit(us(1)), Run::Reuse(false));
        assert_eq!(p.trials, 1);
    }
}
