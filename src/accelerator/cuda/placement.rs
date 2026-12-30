//! Projection for host-visible products and reductions. A prior on compute time and
//! transfer bandwidth avoids running synthetic work in an application.
//! Repeated inputs can amortize one upload over successive operations.
use super::*;
use wishbone_cuda::InputId;

#[derive(PartialEq)]
enum Work {
    Product([InputId; 2], [usize; 3]),
    Reduction(Op, InputId, [usize; 2]),
}
#[derive(Default)]
pub(super) struct History {
    last: Option<Work>,
    repetitions: u32,
}
impl History {
    fn horizon(&mut self, work: Work) -> f64 {
        if self.last.as_ref() == Some(&work) {
            self.repetitions = self.repetitions.saturating_add(1);
        } else {
            self.repetitions = 1;
            self.last = Some(work);
        }
        match self.repetitions {
            1 => 1.,
            2..=4 => 16.,
            5..=16 => 64.,
            // Unchanged operands over a longer sequence can amortize
            // PCIe transfers even against a full CPU worker pool.
            17..=64 => 256.,
            _ => 1024.,
        }
    }
}

/// A conservative starting estimate in nanoseconds. These constants are
/// tunable backend policy and have no effect on explicit placements.
fn estimate(
    [m, k, n]: [usize; 3],
    width: usize,
    ordered: bool,
    workers: usize,
    units: usize,
    horizon: f64,
    hit: bool,
) -> bool {
    let input = ((m + n) * k * width) as f64;
    let output = (m * n * width) as f64;
    let precision = if width == 4 { 2.0 } else { 1.0 };
    let lanes = (units as f64 / 50.).clamp(0.05, 3.);
    let (cpu, compute) = if m == 1 && n == 1 {
        let streams = workers.min(6) as f64;
        (
            input / (62. * streams) + if streams > 1. { 12000. } else { 0. },
            input / (700. * lanes),
        )
    } else {
        let work = 2. * (m as f64) * (n as f64) * (k as f64);
        // faer partitions both output dimensions. Account for decreasing
        // returns as the runtime admits additional CPU workers.
        let active = (workers as f64).min((work / 1_000_000.).max(1.));
        let effective = 1. + (active - 1.) * 0.70;
        // Measure operations per nanosecond on resident inputs. Use
        // the actual product path, including the ordered F64 kernel.
        let peak = if width == 4 {
            5800.
        } else if ordered {
            525.
        } else {
            236.
        };
        (
            work / (76. * precision * effective)
                + output / 48.
                + if workers > 1 { 14000. } else { 0. },
            work / (peak * lanes),
        )
    };
    let upload = if hit { 0. } else { input / (11. * horizon) };
    let device = 14000. + compute + output / 13. + upload;
    // Avoid changing plans on small projected differences.
    device * 1.08 < cpu
}

/// Automatic dispatch is restricted to real native products with a suitable
/// workspace and canonical correspondence. A busy device stays undisturbed.
pub(crate) fn prefer<D: Domain, T: DType, const L: usize, const R: usize>(
    x: &View<'_, D, T, L>,
    y: &View<'_, D, T, R>,
    [m, k, n]: [usize; 3],
) -> bool {
    if crate::policy::selection() != Some(AUTOMATIC)
        || D::COUNT != 1
        || !T::INFALLIBLE
        || k == 0
        || m == 0
        || n == 0
        || (m == 1 && n == 1 && k < 131072)
        || ((m != 1 || n != 1)
            && (m < 32 || n < 32 || k < 32 || m.saturating_mul(k).saturating_mul(n) < 2_000_000))
    {
        return false;
    }
    let Ok(rt) = Runtime::current() else {
        return false;
    };
    if rt.bitwise_policy() {
        return false;
    }
    let (Some(a), Some(b)) = (key(x), key(y)) else {
        return false;
    };
    let width = size_of::<Scalar<D, T>>();
    let sizes = [
        m.saturating_mul(k),
        k.saturating_mul(n),
        m.saturating_mul(n),
    ];
    if sizes.iter().any(|&n| n > i32::MAX as usize) {
        return false;
    }
    let [left, right, out] = sizes.map(|v| v.saturating_mul(width));
    let Ok(fleet) = rt.fleet() else {
        return false;
    };
    let Some(card) = fleet.cards.first() else {
        return false;
    };
    let Ok(engine) = card.engine.try_lock() else {
        return false;
    };
    let component = if width == 4 {
        Precision::F32
    } else {
        Precision::F64
    };
    let ordered = ordered_product(
        Format {
            component,
            complex: false,
        },
        [m, k, n, 1],
        card.info.fp32_to_fp64,
    );
    let scratch = if ordered { 8 } else { 4 << 20 };
    let needed = left
        .saturating_add(right)
        .saturating_add(out)
        .saturating_add(scratch + 3 * 256);
    if needed > engine.capacity() {
        return false;
    }
    let hit = engine.has_inputs([&a, &b], [left, right]);
    let horizon = if crate::runtime::observing() {
        card.history
            .lock()
            .unwrap()
            .horizon(Work::Product([a, b], [m, k, n]))
    } else {
        1.
    };
    estimate(
        [m, k, n],
        width,
        ordered,
        rt.cpu_threads(),
        engine.units(),
        horizon,
        hit,
    ) && if ordered {
        Engine::has_compiler()
    } else {
        Engine::has_blas()
    }
}

// Time in nanoseconds. Sums stream a single operand. Norms also do
// exponent extraction and scaled squares. Private pool overhead and
// diminishing CPU memory bandwidth matter more than peak FLOP rates.
fn scalar_estimate(
    op: Op,
    bytes: usize,
    workers: usize,
    units: usize,
    horizon: f64,
    repetitions: u32,
    hit: bool,
) -> bool {
    let (cpu_rate, saturation, gpu_rate) = match op {
        Op::Sum | Op::ReduceProduct => (70., 8, 1100.),
        Op::Norm => (50., 5, 340.),
        Op::Min | Op::Max => (42., 10, 310.),
        _ => return false,
    };
    let bytes = bytes as f64;
    let lanes = (units as f64 / 50.).clamp(0.05, 3.);
    let cpu =
        bytes / (cpu_rate * workers.min(saturation) as f64) + if workers > 1 { 11000. } else { 0. };
    let gpu = 14000. + bytes / (gpu_rate * lanes);
    let upload = if hit { 0. } else { bytes / 11. };
    // When the saving is marginal, wait until the observed run is
    // itself long enough to repay one transfer before projecting ahead.
    if gpu * 1.25 >= cpu && (cpu - gpu) * f64::from(repetitions) < upload {
        return false;
    }
    (gpu + upload / horizon) * 1.08 < cpu
}

/// Partial reductions return a full host array. Short sequences expose
/// parallelism across outputs. Longer ones benefit from a reduction tree
/// once there are enough terms to split each output across lanes.
fn partial_estimate(
    op: Op,
    bytes: usize,
    returned: usize,
    workers: usize,
    units: usize,
    horizon: f64,
    hit: bool,
) -> bool {
    let terms = bytes / returned;
    if terms < 8 {
        return false;
    }
    let rate = match op {
        // Mapped lanes advance through consecutive runs with counters.
        // Short reductions no longer decode coordinates per element.
        Op::Sum | Op::ReduceProduct => 850.,
        Op::Min | Op::Max => 350.,
        _ => return false,
    };
    let bytes = bytes as f64;
    let returned = returned as f64;
    let cpu = if workers == 1 {
        bytes / 56.
    } else {
        18000. + bytes / (45. * workers.min(10) as f64) + returned / 64.
    };
    let lanes = (units as f64 / 50.).clamp(0.05, 3.);
    let upload = if hit { 0. } else { bytes / 11. };
    let gpu = 9000. + bytes / (rate * lanes) + returned / 14.;
    (gpu + upload / horizon) * 1.08 < cpu
}

/// Only native, contiguous inputs qualify. The device may already hold
/// an immutable operand from a different operation.
pub(crate) fn prefer_reduction<D: Domain, T: DType, const N: usize>(
    op: Op,
    x: &View<'_, D, T, N>,
    len: usize,
    outputs: usize,
) -> bool {
    if crate::policy::selection() != Some(AUTOMATIC)
        || D::COUNT != 1
        || !T::INFALLIBLE
        || !(262144..=i32::MAX as usize).contains(&len)
        || x.dense().is_none()
    {
        return false;
    }
    let Ok(rt) = Runtime::current() else {
        return false;
    };
    if rt.bitwise_policy() {
        return false;
    }
    let Some(id) = key(x) else { return false };
    let Some(card) = rt.fleet().ok().and_then(|fleet| fleet.cards.first()) else {
        return false;
    };
    let Ok(engine) = card.engine.try_lock() else {
        return false;
    };
    let bytes = len.saturating_mul(size_of::<Scalar<D, T>>());
    let returned = outputs.saturating_mul(size_of::<Scalar<D, T>>());
    let extra = if outputs == 1 {
        0
    } else {
        bytes / 8 + returned.saturating_mul(2)
    };
    if bytes.saturating_add(1 << 16).saturating_add(extra) > engine.capacity() {
        return false;
    }
    let hit = engine.has_inputs([&id], [bytes]);
    let (horizon, repetitions) = if crate::runtime::observing() {
        let mut history = card.history.lock().unwrap();
        (
            history.horizon(Work::Reduction(op, id, [len, outputs])),
            history.repetitions,
        )
    } else {
        (1., 1)
    };
    if outputs > 1 {
        return partial_estimate(
            op,
            bytes,
            returned,
            rt.cpu_threads(),
            engine.units(),
            horizon,
            hit,
        );
    }
    scalar_estimate(
        op,
        bytes,
        rt.cpu_threads(),
        engine.units(),
        horizon,
        repetitions,
        hit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn sustained_reuse_resets_on_write_or_reshape() {
        let mut history = History::default();
        let input = || InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        let keys = [input(), input()];
        let dot = [1, 1 << 20, 1];
        let mut horizon = 0.;
        for _ in 0..17 {
            horizon = history.horizon(Work::Product(keys.clone(), dot));
        }
        assert!(estimate(dot, 8, false, 12, 50, horizon, false));
        assert_eq!(
            history.horizon(Work::Product(keys.clone(), [1, 1 << 18, 4])),
            1.
        );
        assert_eq!(history.horizon(Work::Product(keys.clone(), dot)), 1.);
        assert_eq!(history.horizon(Work::Product(keys.clone(), dot)), 16.);
        assert_eq!(
            history.horizon(Work::Product([keys[0].clone(), input()], dot)),
            1.
        );
    }
    #[test]
    fn reductions_pay_for_transfers_and_distinguish_operations() {
        let size = 8 << 20;
        for op in [Op::Min, Op::Max] {
            assert!(!scalar_estimate(op, size, 1, 50, 1., 1, false));
            assert!(scalar_estimate(op, size, 1, 50, 16., 2, false));
            assert!(scalar_estimate(op, size, 4, 50, 64., 5, false));
            assert!(!scalar_estimate(op, size, 12, 50, 1024., 256, true));
        }
        for op in [Op::Sum, Op::ReduceProduct, Op::Norm] {
            assert!(!scalar_estimate(op, size, 1, 50, 1., 1, false));
            assert!(scalar_estimate(op, size, 1, 50, 16., 2, false));
            assert!(scalar_estimate(op, size, 4, 50, 1., 1, true));
            assert!(!scalar_estimate(op, size, 4, 4, 1., 1, true));
            assert!(!scalar_estimate(op, size, 12, 50, 1024., 65, false));
            assert!(scalar_estimate(op, size, 12, 50, 1024., 256, false));
        }
        let id = InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        let mut history = History::default();
        let mut horizon = |op| history.horizon(Work::Reduction(op, id.clone(), [size, 1]));
        assert_eq!(horizon(Op::Sum), 1.);
        assert_eq!(horizon(Op::Sum), 16.);
        assert_eq!(horizon(Op::Norm), 1.);
    }
    #[test]
    fn partial_outputs_pay_for_every_readback() {
        let n = 131075 * 8;
        for op in [Op::Sum, Op::ReduceProduct, Op::Min, Op::Max] {
            assert!(!partial_estimate(op, n * 12, n, 1, 50, 1., false));
            assert!(partial_estimate(op, n * 12, n, 1, 50, 64., false));
            assert!(partial_estimate(op, n * 12, n, 2, 50, 64., false));
            assert!(!partial_estimate(op, n * 12, n, 12, 50, 1024., true));
            assert!(!partial_estimate(op, n * 4, n, 1, 50, 1024., true));
        }
        let n = 16 * 521 * 8;
        assert!(!partial_estimate(Op::Sum, n * 168, n, 4, 50, 16., false));
        assert!(partial_estimate(Op::Sum, n * 168, n, 4, 50, 256., false));
        assert!(!partial_estimate(Op::Sum, n * 168, n, 4, 12, 64., false));
        assert!(!partial_estimate(Op::Sum, n * 168, n, 12, 50, 1., false));
        assert!(partial_estimate(Op::Sum, n * 168, n, 12, 50, 256., false));
        assert!(partial_estimate(Op::Sum, n * 168, n, 12, 50, 1., true));
    }
    #[test]
    fn ordered_complex_products_respect_shape_and_hardware() {
        let single = Format {
            component: Precision::F32,
            complex: true,
        };
        let double = Format {
            component: Precision::F64,
            complex: true,
        };
        for format in [single, double] {
            assert!(ordered_product(format, [31, 33, 63, 1], 64));
            assert!(!ordered_product(format, [31, 33, 63, 2], 64));
            assert!(!ordered_product(format, [31, 33, 1, 1], 64));
            assert!(!ordered_product(format, [64, 512, 64, 1], 64));
        }
        let large = [384, 385, 387, 1];
        assert!(!ordered_product(single, large, 64));
        assert!(!ordered_product(double, large, 2));
        assert!(ordered_product(double, large, 64));
    }
    #[test]
    fn fused_products_charge_transfers_and_follow_available_workers() {
        let dims = [384, 385, 387];
        assert!(ordered_product(
            Format {
                component: Precision::F64,
                complex: false
            },
            [384, 385, 387, 1],
            64
        ));
        assert!(!ordered_product(
            Format {
                component: Precision::F64,
                complex: false
            },
            [384, 385, 387, 1],
            2
        ));
        assert!(!ordered_product(
            Format {
                component: Precision::F64,
                complex: false
            },
            [384, 385, 387, 2],
            64
        ));
        assert!(!estimate(dims, 8, true, 4, 50, 1., false));
        assert!(estimate(dims, 8, true, 4, 50, 16., false));
        assert!(!estimate(dims, 8, true, 4, 24, 16., false));
        assert!(estimate(dims, 8, true, 6, 50, 16., false));
        assert!(!estimate(dims, 8, true, 7, 50, 1024., true));
        assert!(!estimate(dims, 8, true, 12, 50, 1024., true));
    }
    #[test]
    fn transfers_and_capacity_change_the_preference() {
        let dot = [1, 1 << 20, 1];
        assert!(!estimate(dot, 8, false, 1, 50, 1., false));
        assert!(estimate(dot, 8, false, 1, 50, 16., false));
        assert!(estimate(dot, 8, false, 12, 50, 1., true));
        assert!(estimate([1024; 3], 4, false, 8, 50, 1., false));
        assert!(!estimate([384; 3], 8, false, 12, 50, 1., false));
        assert!(!estimate([384; 3], 8, false, 12, 50, 16., true));
        assert!(estimate([384; 3], 8, false, 1, 50, 1., false));
    }
}
