//! Shared comparison rules. Each candidate and its baseline use the same
//! units, e.g. transfer bytes for a layout or nanoseconds for placement.
#[derive(Clone, Copy)]
pub(crate) struct Cost {
    pub setup: f64,
    pub step: f64,
}
impl Cost {
    pub fn preferred(self, baseline: f64, uses: f64) -> bool {
        // Pay setup once. Leave a margin for noise and unmodelled overhead.
        uses >= 1.
            && uses.is_finite()
            && baseline.is_finite()
            && (self.step + self.setup / uses) * 1.08 < baseline
    }
}

#[derive(Clone, Copy)]
pub(crate) struct Footprint {
    pub retained: usize,
    pub scratch: usize,
    pub output: usize,
}
impl Footprint {
    pub fn fits(self, available: usize) -> bool {
        self.retained
            .checked_add(self.scratch)
            .and_then(|n| n.checked_add(self.output))
            .is_some_and(|n| n <= available)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn conversion_and_peak_live_costs() {
        let plan = Cost {
            setup: 100.,
            step: 20.,
        };
        assert!(!plan.preferred(40., 1.));
        assert!(plan.preferred(40., 10.));
        assert!(!plan.preferred(21., 1e6));
        let bytes = Footprint {
            retained: 80,
            scratch: 10,
            output: 10,
        };
        assert!(bytes.fits(100));
        assert!(!bytes.fits(99));
        assert!(
            !Footprint {
                retained: usize::MAX,
                ..bytes
            }
            .fits(usize::MAX)
        );
    }
}
