//! Projection for host-visible products and reductions. A prior on compute time and
//! transfer bandwidth avoids running synthetic work in an application.
//! Repeated inputs can amortize one upload over successive operations.
use super::*;
use crate::runtime::planning::{Cost, Footprint};
use wishbone_cuda::InputId;

#[derive(PartialEq)]
enum Work {
    Product(Op, [InputId; 2], [usize; 4]),
    Reduction(Op, InputId, [usize; 2]),
}
impl Work {
    // A projection can carry over only to a new set of inputs with the
    // same mathematical operation, extents and affine selection. This
    // never implies that an input is resident.
    fn similar(&self, other: &Self) -> bool {
        let fresh = |a: &InputId, b: &InputId| a.region == b.region && a != b;
        match (self, other) {
            (Self::Reduction(op, a, dims), Self::Reduction(next, b, shape)) => {
                op == next && dims == shape && fresh(a, b)
            }
            (Self::Product(op, [a, b], dims), Self::Product(next, [x, y], shape)) => {
                op == next && dims == shape && fresh(a, x) && fresh(b, y) && a != y && b != x
            }
            _ => false,
        }
    }
}
#[derive(Default)]
pub(super) struct History {
    recent: std::collections::VecDeque<(Work, u32, Format)>,
    repetitions: u32,
}
impl History {
    #[cfg(test)]
    fn horizon(&mut self, work: Work) -> f64 {
        self.project(
            work,
            Format {
                component: Precision::F64,
                complex: false,
            },
        )
        .0
    }
    fn project(&mut self, work: Work, format: Format) -> (f64, u32) {
        // Keep independent inputs hot when a workload alternates operations.
        // InputId retains only a generation token. A write issues a new token.
        // A changed product shape on the same regions restarts its horizon.
        let prior = self
            .recent
            .iter()
            .position(|(key, _, _)| match (key, &work) {
                (Work::Product(op, ids, _), Work::Product(next, new_ids, _)) => {
                    op == next && ids == new_ids
                }
                _ => key == &work,
            })
            .and_then(|i| self.recent.remove(i));
        self.repetitions = match prior {
            Some((key, n, f)) if key == work && f == format => n.saturating_add(1),
            _ => 1,
        };
        // Estimate the length of the next series from three consecutive
        // matching series. Use the shortest observed run, capped at 256.
        // A one-shot series or an intervening change cancels the prior.
        let mut predicted = 1;
        if self.recent.len() >= 3 {
            let series = &self.recent;
            if (0..3).all(|i| {
                let (old, n, f) = &series[i];
                *n >= 32
                    && *f == format
                    && work.similar(old)
                    && (0..i).all(|j| old.similar(&series[j].0))
            }) {
                predicted = series[0].1.min(series[1].1).min(series[2].1).min(256);
            }
        }
        if self.recent.len() == 32 {
            self.recent.pop_back();
        }
        self.recent.push_front((work, self.repetitions, format));
        let horizon: f64 = match self.repetitions {
            1 => 1.,
            2..=4 => 16.,
            5..=16 => 64.,
            // Unchanged operands over a longer sequence can amortize
            // PCIe transfers even against a full CPU worker pool.
            17..=64 => 256.,
            _ => 1024.,
        };
        (
            horizon.max(f64::from(predicted)),
            self.repetitions.max(predicted),
        )
    }
}

/// A conservative starting estimate in nanoseconds. These constants are
/// tunable backend policy and have no effect on explicit placements.
fn estimate(
    [m, k, n, batches]: [usize; 4],
    format: Format,
    ordered: bool,
    workers: usize,
    units: usize,
    horizon: f64,
    resident: [bool; 2],
) -> bool {
    let plane = format.width() as f64 * batches as f64;
    let input = (m as f64 + n as f64) * k as f64 * plane;
    let output = m as f64 * n as f64 * plane;
    let single = format.component == Precision::F32;
    let precision = if single { 2.0 } else { 1.0 };
    let lanes = (units as f64 / 50.).clamp(0.05, 3.);
    let (cpu, compute) = if m == 1 && n == 1 {
        // Bytes per nanosecond for native dot kernels. Both complex
        // components contribute to the input traffic. The larger working
        // set of double complex vectors needs more workers to saturate.
        let (cpu_rate, saturation, device_rate) = match (format.complex, single) {
            (false, _) => (62., 6, 700.),
            (true, true) => (70., 7, 2100.),
            (true, false) => (44., 8, 1250.),
        };
        let streams = workers.min(saturation) as f64;
        (
            input / (cpu_rate * streams) + if streams > 1. { 12000. } else { 0. },
            input / (device_rate * lanes),
        )
    } else if n == 1 && batches > 1 {
        // A matrix paired with a single vector streams each coefficient
        // just once. Charge the two inputs and allow for the CPU working
        // set to saturate before all workers have been used.
        // Short rows in matrix-vector batches saturate host bandwidth
        // before a dot product over two long consecutive vectors.
        let cpu_rate = if format.complex { 42. } else { 40. };
        let streams = workers.min(7) as f64;
        (
            input / (cpu_rate * streams) + if workers > 1 { 12000. } else { 0. },
            input / (1100. * lanes),
        )
    } else {
        // One complex multiply-add performs four component
        // multiplications and four additions. Charge each component
        // once for data movement, independently of arithmetic cost.
        let ops = if format.complex { 8. } else { 2. };
        let work = ops * (m as f64) * (n as f64) * (k as f64) * batches as f64;
        // faer partitions both output dimensions. Account for decreasing
        // returns as the runtime admits additional CPU workers.
        let (grain, scaling) = if format.complex {
            (2_500_000., 0.90)
        } else {
            (1_000_000., 0.70)
        };
        let active = (workers as f64).min((work / grain).max(1.));
        let effective = 1. + (active - 1.) * scaling;
        // Matched host measurements of both single matrices and pairs
        // of component planes flatten near six effective F64 workers.
        let effective = if !single && batches == 1 {
            effective.min(6.)
        } else {
            effective
        };
        // Measure operations per nanosecond on resident inputs. Use
        // the actual product path, including the ordered F64 kernel.
        let peak = match (single, format.complex, ordered) {
            (true, true, _) => 13500.,
            (true, false, _) => 5800.,
            // Small F64 grids have too few independent accumulators
            // to occupy the full device while processing a long row.
            (false, true, true) if m * n * batches < 32768 => 400.,
            (false, _, true) => 525.,
            (false, true, false) => 315.,
            (false, false, false) => 236.,
        };
        // A modest single real F64 product submits fewer host tiles. Use
        // the estimated active workers for its dispatch cost, capped at
        // the full-team estimate. Readback still costs every output byte.
        let handoff = if workers <= 1 {
            0.
        } else if !single && !format.complex && batches == 1 {
            (4000. + active * 1000.).min(14000.)
        } else {
            14000.
        };
        (
            work / (76. * precision * effective)
                // Independent members write many shorter rows.
                + output / if batches > 1 { 26. } else { 48. }
                + handoff,
            work / (peak * lanes),
        )
    };
    // One input can survive a write to its partner or be shared
    // across a series of otherwise unrelated contractions.
    let missing = (if resident[0] { 0 } else { m }) + (if resident[1] { 0 } else { n });
    Cost {
        setup: missing as f64 * k as f64 * plane / 11.,
        step: 14000. + compute + output / 13.,
    }
    .preferred(cpu, horizon)
}

/// Automatic dispatch is restricted to native products with a suitable
/// workspace and canonical correspondence. A busy device stays undisturbed.
pub(crate) fn prefer<D: Domain, T: DType, const L: usize, const R: usize>(
    op: Op,
    x: &View<'_, D, T, L>,
    y: &View<'_, D, T, R>,
    [m, k, n, batches]: [usize; 4],
) -> bool {
    if crate::policy::selection() != Some(AUTOMATIC)
        || !T::NATIVE_FLOAT
        || batches == 0
        || k == 0
        || m == 0
        || n == 0
        || match (m, n, batches) {
            (1, 1, 1) => k < 131072 * D::COUNT,
            (_, 1, b) if b > 1 => {
                m < 2 || k < 24 || m.saturating_mul(k).saturating_mul(b) < 262_144
            }
            _ => {
                m < 32
                    || n < 32
                    || k < 32
                    || m.saturating_mul(k)
                        .saturating_mul(n)
                        .saturating_mul(batches)
                        < 2_000_000
            }
        }
    {
        return false;
    }
    let Ok(rt) = Runtime::active() else {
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
    ]
    .map(|n| n.saturating_mul(batches));
    if sizes.iter().any(|&n| n > i32::MAX as usize) {
        return false;
    }
    let [left, right, out] = sizes.map(|v| v.saturating_mul(width));
    let Ok(fleet) = rt.fleet() else {
        return false;
    };
    let Some(card) = fleet.first_eligible() else {
        return false;
    };
    let Ok(engine) = card.engine.try_lock() else {
        return false;
    };
    let Ok(component) = precision::<T>() else {
        return false;
    };
    if !component.supports(op) {
        return false;
    }
    let format = Format {
        component,
        complex: D::COUNT == 2,
    };
    let ordered = ordered_product(format, [m, k, n, batches], card.info.fp32_to_fp64);
    let scratch = if ordered { 8 } else { 4 << 20 };
    let needed = Footprint {
        retained: left.saturating_add(right),
        scratch: scratch + 3 * 256,
        output: out,
    };
    if !needed.fits(engine.capacity()) {
        return false;
    }
    let resident = [
        engine.has_inputs([&a], [left]),
        engine.has_inputs([&b], [right]),
    ];
    let horizon = if crate::runtime::observing() {
        let mut history = card.history.lock().unwrap();
        let (projected, repetitions) =
            history.project(Work::Product(op, [a, b], [m, k, n, batches]), format);
        // A matrix family uploads two full stacks. For a modest
        // projected saving, wait for proportional evidence of reuse.
        if batches > 1 {
            projected.min(2. * f64::from(repetitions))
        } else {
            projected
        }
    } else {
        1.
    };
    estimate(
        [m, k, n, batches],
        format,
        ordered,
        rt.cpu_threads(),
        engine.units(),
        horizon,
        resident,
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
    format: Format,
    bytes: usize,
    workers: usize,
    units: usize,
    (horizon, repetitions): (f64, u32),
    hit: bool,
) -> bool {
    // Input bytes already include both components. F64 complex products
    // and scaled norms are arithmetic-limited on the reference device.
    let single = format.component == Precision::F32;
    let (cpu_rate, saturation, gpu_rate) = match (op, format.complex) {
        (Op::Sum, false) => (70., 8, 760.),
        (Op::ReduceProduct, false) => (70., 8, 1100.),
        (Op::Norm, false) => (50., 5, 340.),
        (Op::Min | Op::Max, false) => (42., 10, 310.),
        (Op::Sum, true) if single => (80., 7, 2100.),
        (Op::Sum, true) => (68., 7, 1450.),
        (Op::ReduceProduct, true) if single => (39., 9, 2100.),
        (Op::ReduceProduct, true) => (45., 8, 450.),
        (Op::Norm, true) if single => (55., 5, 1800.),
        (Op::Norm, true) => (51., 5, 400.),
        _ => return false,
    };
    let bytes = bytes as f64;
    let lanes = (units as f64 / 50.).clamp(0.05, 3.);
    let cpu =
        bytes / (cpu_rate * workers.min(saturation) as f64) + if workers > 1 { 11000. } else { 0. };
    // The single real sum has a shorter fixed tail than scaled norms.
    // Treat bandwidth as the limiting term on smaller partitions.
    let launch = if op == Op::Sum && !format.complex {
        10000.
    } else {
        14000.
    };
    let gpu = launch + bytes / (gpu_rate * lanes);
    let upload = if hit { 0. } else { bytes / 11. };
    // When the saving is marginal, wait until the observed run is
    // itself long enough to repay one transfer before projecting ahead.
    if gpu * 1.25 >= cpu && (cpu - gpu) * f64::from(repetitions) < upload {
        return false;
    }
    Cost {
        setup: upload,
        step: gpu,
    }
    .preferred(cpu, horizon)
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
    Cost {
        setup: upload,
        step: gpu,
    }
    .preferred(cpu, horizon)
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
        || (D::COUNT != 1 && outputs != 1)
        || !T::NATIVE_FLOAT
        || !(262144..=i32::MAX as usize).contains(&len)
        || x.dense().is_none()
    {
        return false;
    }
    let Ok(rt) = Runtime::active() else {
        return false;
    };
    if rt.bitwise_policy() || !Engine::has_compiler() {
        return false;
    }
    let Some(id) = key(x) else { return false };
    let Some(card) = rt.fleet().ok().and_then(|fleet| fleet.first_eligible()) else {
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
    let needed = Footprint {
        retained: bytes,
        scratch: 1 << 16,
        output: extra,
    };
    if !needed.fits(engine.capacity()) {
        return false;
    }
    let hit = engine.has_inputs([&id], [bytes]);
    let Ok(component) = precision::<T>() else {
        return false;
    };
    if !component.supports(op) {
        return false;
    }
    let format = Format {
        component,
        complex: D::COUNT == 2,
    };
    let (horizon, repetitions) = if crate::runtime::observing() {
        let mut history = card.history.lock().unwrap();
        history.project(Work::Reduction(op, id, [len, outputs]), format)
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
        format,
        bytes,
        rt.cpu_threads(),
        engine.units(),
        (horizon, repetitions),
        hit,
    )
}

#[cfg(test)]
mod tests {
    use super::*;
    const REAL32: Format = Format {
        component: Precision::F32,
        complex: false,
    };
    const REAL64: Format = Format {
        component: Precision::F64,
        complex: false,
    };
    const COMPLEX32: Format = Format {
        complex: true,
        ..REAL32
    };
    const COMPLEX64: Format = Format {
        complex: true,
        ..REAL64
    };
    #[test]
    fn sustained_reuse_resets_on_write_or_reshape() {
        let mut history = History::default();
        let input = || InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        let keys = [input(), input()];
        let dot = [1, 1 << 20, 1, 1];
        let mut horizon = 0.;
        for _ in 0..17 {
            horizon = history.horizon(Work::Product(Op::Inner, keys.clone(), dot));
        }
        assert!(estimate(dot, REAL64, false, 12, 50, horizon, [false; 2]));
        assert_eq!(
            history.horizon(Work::Product(Op::Inner, keys.clone(), [1, 1 << 18, 4, 1])),
            1.
        );
        assert_eq!(
            history.horizon(Work::Product(Op::Inner, keys.clone(), dot)),
            1.
        );
        assert_eq!(
            history.horizon(Work::Product(Op::Inner, keys.clone(), dot)),
            16.
        );
        assert_eq!(
            history.horizon(Work::Product(Op::Inner, [keys[0].clone(), input()], dot)),
            1.
        );
    }
    #[test]
    fn projected_series_is_bounded_and_does_not_imply_residency() {
        let mut history = History::default();
        let dims = [1 << 20, 1];
        let input = || InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        for count in [95, 80, 128] {
            let key = input();
            for i in 0..count {
                let (horizon, _) =
                    history.project(Work::Reduction(Op::Sum, key.clone(), dims), REAL64);
                if i == 0 {
                    assert_eq!(horizon, 1.);
                }
            }
        }
        let next = || Work::Reduction(Op::Sum, input(), dims);
        assert_eq!(history.project(next(), REAL64), (80., 80));
        assert_eq!(history.repetitions, 1);
        assert_eq!(history.project(next(), REAL64), (1., 1));
        for _ in 0..3 {
            let key = input();
            for _ in 0..512 {
                history.project(Work::Reduction(Op::Sum, key.clone(), dims), REAL64);
            }
        }
        let series = history.project(next(), REAL64);
        assert_eq!(series, (256., 256));
        assert!(scalar_estimate(
            Op::Sum,
            REAL64,
            8 << 20,
            12,
            88,
            series,
            false
        ));
        assert!(!scalar_estimate(
            Op::Sum,
            REAL64,
            8 << 20,
            12,
            88,
            (1., 1),
            false
        ));
        assert_eq!(history.project(next(), REAL32), (1., 1));
        assert_eq!(history.project(next(), REAL64), (1., 1));
    }
    #[test]
    fn complex_dot_uses_residency_and_distinguishes_conjugation() {
        let dims = [1, 1 << 20, 1, 1];
        let id = || InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        let ids = [id(), id()];
        let mut history = History::default();
        for op in [Op::InnerLeft, Op::InnerRight, Op::Product] {
            let product = || Work::Product(op, ids.clone(), dims);
            assert_eq!(history.horizon(product()), 1.);
            assert_eq!(history.horizon(product()), 16.);
        }
        for fmt in [COMPLEX32, COMPLEX64] {
            assert!(!estimate(dims, fmt, false, 1, 50, 1., [false; 2]));
            assert!(estimate(dims, fmt, false, 1, 50, 16., [false; 2]));
            assert!(!estimate(dims, fmt, false, 12, 50, 16., [false; 2]));
            assert!(estimate(dims, fmt, false, 12, 50, 256., [false; 2]));
            assert!(estimate(dims, fmt, false, 12, 50, 1., [true; 2]));
            assert!(!estimate(dims, fmt, false, 12, 4, 1., [true; 2]));
        }
    }
    #[test]
    fn reductions_pay_for_transfers_and_distinguish_operations() {
        let size = 8 << 20;
        for op in [Op::Min, Op::Max] {
            assert!(!scalar_estimate(op, REAL64, size, 1, 50, (1., 1), false));
            assert!(scalar_estimate(op, REAL64, size, 1, 50, (16., 2), false));
            assert!(scalar_estimate(op, REAL64, size, 4, 50, (64., 5), false));
            assert!(!scalar_estimate(
                op,
                REAL64,
                size,
                12,
                50,
                (1024., 256),
                true
            ));
        }
        for op in [Op::Sum, Op::ReduceProduct, Op::Norm] {
            assert!(!scalar_estimate(op, REAL64, size, 1, 50, (1., 1), false));
            assert!(scalar_estimate(op, REAL64, size, 1, 50, (16., 2), false));
            assert!(scalar_estimate(op, REAL64, size, 4, 50, (1., 1), true));
            assert!(!scalar_estimate(op, REAL64, size, 4, 4, (1., 1), true));
            assert!(!scalar_estimate(
                op,
                REAL64,
                size,
                12,
                50,
                (1024., 65),
                false
            ));
            assert!(scalar_estimate(
                op,
                REAL64,
                size,
                12,
                50,
                (1024., 256),
                false
            ));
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
        assert_eq!(horizon(Op::Sum), 16.);
        assert_eq!(horizon(Op::Norm), 16.);
    }
    #[test]
    fn single_complex_reductions_include_transfer_and_component_cost() {
        for op in [Op::Sum, Op::ReduceProduct, Op::Norm] {
            for format in [COMPLEX32, COMPLEX64] {
                let bytes = (1 << 20) * format.width();
                assert!(!scalar_estimate(op, format, bytes, 1, 50, (1., 1), false));
                assert!(scalar_estimate(op, format, bytes, 4, 50, (1., 1), true));
                assert!(scalar_estimate(op, format, bytes, 4, 50, (256., 17), false));
            }
        }
        // A small partition can finish a sum while a product of the
        // same complex operands would be slower than the CPU.
        let size = 16 << 20;
        assert!(scalar_estimate(
            Op::Sum,
            COMPLEX64,
            size,
            12,
            24,
            (1., 1),
            true
        ));
        assert!(!scalar_estimate(
            Op::ReduceProduct,
            COMPLEX64,
            size,
            12,
            24,
            (1., 1),
            true
        ));
        assert!(!scalar_estimate(
            Op::ReduceProduct,
            COMPLEX64,
            size,
            12,
            50,
            (1024., 65),
            false
        ));
        assert!(scalar_estimate(
            Op::ReduceProduct,
            COMPLEX64,
            size,
            12,
            50,
            (1024., 512),
            false
        ));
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
        for format in [COMPLEX32, COMPLEX64] {
            assert!(ordered_product(format, [31, 33, 63, 1], 64));
            assert!(ordered_product(format, [31, 33, 63, 2], 64));
            assert!(!ordered_product(format, [31, 33, 1, 1], 64));
            assert!(!ordered_product(format, [64, 512, 64, 1], 64));
        }
        assert!(ordered_product(COMPLEX32, [32, 96, 127, 1], 64));
        assert!(!ordered_product(COMPLEX32, [128, 129, 131, 1], 64));
        assert!(ordered_product(COMPLEX64, [129, 257, 129, 1], 64));
        assert!(ordered_product(COMPLEX64, [31, 256, 256, 1], 64));
        assert!(!ordered_product(COMPLEX64, [128, 1024, 128, 1], 64));
        let large = [384, 385, 387, 1];
        assert!(!ordered_product(COMPLEX32, large, 64));
        assert!(!ordered_product(COMPLEX64, large, 2));
        assert!(ordered_product(COMPLEX64, large, 64));
    }
    #[test]
    fn batched_products_distinguish_member_shape_and_device() {
        for f in [REAL32, REAL64, COMPLEX32, COMPLEX64] {
            assert!(ordered_product(f, [3, 3, 3, 32771], 64));
            assert!(ordered_product(f, [3, 3, 1, 32771], 64));
            assert_eq!(ordered_product(f, [48, 49, 1, 513], 64), f == REAL64);
            assert!(!ordered_product(f, [384, 385, 387, 3], 64));
        }
        for width in [15, 16, 31, 64, 65] {
            assert_eq!(
                ordered_product(REAL64, [32, width, 1, 256], 64),
                (16..=64).contains(&width)
            );
            assert!(!ordered_product(REAL64, [32, width, 1, 255], 64));
        }
        assert!(ordered_product(REAL32, [32, 151, 48, 41], 64));
        assert!(!ordered_product(COMPLEX32, [32, 151, 48, 41], 64));
        assert!(ordered_product(COMPLEX32, [96, 97, 99, 33], 64));
        assert!(!ordered_product(REAL32, [96, 97, 99, 33], 64));
        assert!(ordered_product(REAL64, [96, 97, 99, 33], 64));
        assert!(!ordered_product(REAL64, [96, 97, 99, 33], 2));
    }
    #[test]
    fn fused_products_charge_transfers_and_follow_available_workers() {
        let dims = [384, 385, 387, 1];
        assert!(ordered_product(REAL64, [384, 385, 387, 1], 64));
        assert!(!ordered_product(REAL64, [384, 385, 387, 1], 2));
        assert!(!ordered_product(REAL64, [384, 385, 387, 2], 64));
        assert!(!estimate(dims, REAL64, true, 4, 50, 1., [false; 2]));
        assert!(estimate(dims, REAL64, true, 4, 50, 16., [false; 2]));
        assert!(!estimate(dims, REAL64, true, 4, 24, 16., [false; 2]));
        assert!(estimate(dims, REAL64, true, 6, 50, 16., [false; 2]));
        assert!(!estimate(dims, REAL64, true, 12, 88, 1., [false; 2]));
        assert!(estimate(dims, REAL64, true, 12, 88, 16., [false; 2]));
        assert!(!estimate(dims, REAL64, true, 7, 50, 1024., [true; 2]));
        assert!(!estimate(dims, REAL64, true, 12, 50, 1024., [true; 2]));
    }
    #[test]
    fn complex_products_charge_for_both_components() {
        let large = [384, 385, 387, 1];
        let medium = [128, 129, 131, 1];
        assert!(estimate(large, COMPLEX32, false, 12, 50, 16., [false; 2]));
        assert!(estimate(large, COMPLEX64, true, 4, 50, 16., [false; 2]));
        assert!(!estimate(large, COMPLEX64, true, 12, 88, 1., [false; 2]));
        assert!(estimate(large, COMPLEX64, true, 12, 88, 16., [false; 2]));
        assert!(!estimate(large, COMPLEX64, true, 8, 50, 1024., [true; 2]));
        assert!(!estimate(large, COMPLEX64, true, 4, 24, 16., [false; 2]));
        assert!(!estimate(medium, COMPLEX32, false, 4, 50, 1., [false; 2]));
        assert!(estimate(medium, COMPLEX32, false, 4, 50, 1., [false, true]));
        assert!(estimate(medium, COMPLEX32, false, 4, 50, 16., [false; 2]));
        assert!(estimate(medium, COMPLEX32, false, 12, 50, 64., [false; 2]));
        assert!(estimate(medium, COMPLEX64, true, 2, 50, 16., [false; 2]));
        assert!(!estimate(medium, COMPLEX64, true, 4, 50, 1024., [true; 2]));
    }
    #[test]
    fn matrix_vector_pairs_consider_bandwidth_and_input_reuse() {
        let short = [48, 49, 1, 513];
        assert!(!estimate(short, REAL64, false, 12, 88, 1., [false; 2]));
        assert!(estimate(short, REAL64, false, 12, 88, 100., [false; 2]));
        let dims = [128, 128, 1, 65];
        assert!(!estimate(dims, COMPLEX32, false, 4, 50, 1., [false; 2]));
        assert!(estimate(dims, COMPLEX32, false, 4, 50, 64., [false; 2]));
        assert!(estimate(dims, REAL64, false, 4, 50, 1., [true; 2]));
        assert!(!estimate(dims, REAL64, false, 12, 12, 1., [true; 2]));
    }
    #[test]
    fn family_cost_includes_all_transfers_and_product_work() {
        let dims = [96, 97, 99, 33];
        assert!(!estimate(dims, COMPLEX32, true, 4, 50, 1., [false; 2]));
        assert!(estimate(dims, COMPLEX32, true, 4, 50, 16., [false; 2]));
        assert!(!estimate(dims, COMPLEX32, true, 12, 50, 12., [false; 2]));
        assert!(estimate(dims, COMPLEX32, true, 12, 50, 128., [false; 2]));
        assert!(!estimate(dims, REAL64, true, 12, 50, 1024., [true; 2]));
        assert!(estimate(dims, REAL64, true, 1, 50, 16., [false; 2]));
        let key = || InputId {
            generation: std::sync::Arc::new(()),
            region: [0; 4],
        };
        let ids = [key(), key()];
        let mut history = History::default();
        let mut work =
            |b| history.horizon(Work::Product(Op::Product, ids.clone(), [96, 97, 99, b]));
        assert_eq!(work(2), 1.);
        assert_eq!(work(2), 16.);
        assert_eq!(work(3), 1.);
    }
    #[test]
    fn modest_real_products_include_the_cost_of_returning_the_result() {
        let shape = [128, 129, 131, 1];
        assert!(!estimate(shape, REAL64, false, 12, 88, 256., [true; 2]));
        assert!(estimate(shape, REAL64, false, 1, 88, 256., [true; 2]));
        assert!(estimate(
            [384, 385, 387, 1],
            REAL64,
            true,
            12,
            88,
            256.,
            [true; 2]
        ));
    }
    #[test]
    fn transfers_and_capacity_change_the_preference() {
        let dot = [1, 1 << 20, 1, 1];
        assert!(!estimate(dot, REAL64, false, 1, 50, 1., [false; 2]));
        assert!(estimate(dot, REAL64, false, 1, 50, 16., [false; 2]));
        assert!(estimate(dot, REAL64, false, 12, 50, 1., [true; 2]));
        assert!(estimate(
            [1024, 1024, 1024, 1],
            REAL32,
            false,
            8,
            50,
            1.,
            [false; 2]
        ));
        assert!(!estimate(
            [384, 384, 384, 1],
            REAL64,
            false,
            12,
            50,
            1.,
            [false; 2]
        ));
        assert!(!estimate(
            [384, 384, 384, 1],
            REAL64,
            false,
            12,
            50,
            16.,
            [true; 2]
        ));
        assert!(estimate(
            [384, 384, 384, 1],
            REAL64,
            false,
            1,
            50,
            1.,
            [false; 2]
        ));
    }
}
