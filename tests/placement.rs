//! Local overrides never leak to other calculations or alter destination identity.
use wishbone::{Reason, Result, prelude::*, runtime::*};

#[test]
fn startup_and_admission() -> Result<()> {
    for config in [
        Runtime::DEFAULT.limit(CPU, threads(0)),
        Runtime::DEFAULT.limit(CPU, percent(101)),
        Runtime::DEFAULT.limit(RAM, gib(usize::MAX)),
        Runtime::DEFAULT.limit(RAM, percent(0)),
        Runtime::DEFAULT.collect(TRACE).trace_capacity(0),
    ] {
        assert_eq!(config.start().unwrap_err().reason, Reason::InvalidPolicy);
    }
    let workers = std::thread::available_parallelism().unwrap().get().min(2);
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(AUTOMATIC)
        .collect(TRACE)
        .bitwise(true)
        .limit(CPU, threads(workers))
        .limit(RAM, mib(8))
        .start()?;
    assert_eq!(rt.cpu_threads(), workers);
    assert_eq!(rt.statistics().config().memory_budget, 8 << 20);
    assert_eq!(
        Runtime::DEFAULT.start().unwrap_err().reason,
        Reason::AlreadyInitialized
    );
    let a = scalar!(Real, F32, 2.0)?;
    let n = 32783;
    let x = Vector::new(Axis::new(n, None, None)?, Values(vec![a; n]))?;
    std::thread::scope(|s| {
        for _ in 0..4 {
            let x = &x;
            s.spawn(move || {
                let y = x
                    .result_in(NEW_OBJ)
                    .execute_on(CPU)
                    .componentwise_addition(x, Pairing::ALIGNED)
                    .unwrap()
                    .scalar_multiplication(&a)
                    .unwrap()
                    .finish();
                assert_eq!(
                    y.read_component(Flat(n)).unwrap(),
                    scalar!(Real, F32, 8.0).unwrap()
                );
            });
        }
    });
    let history = rt.statistics();
    assert!(history.events().all(|e| e.workers <= workers));
    assert_eq!(
        history
            .events()
            .filter(|e| e.operation == "scalar_multiplication")
            .count(),
        4
    );
    assert_eq!(history.config().execution, AUTOMATIC);
    // Two partial blocks sit just below the threshold for a parallel
    // dispatch. A serial worker must process both, including the short tail.
    rt.configure(rt.statistics().config().bitwise(false))?;
    let rows = 6001;
    let positions = Tensor::new(
        [Axis::new(rows, None, None)?, Axis::new(3, None, None)?],
        Values(vec![a; 3 * rows]),
    )?;
    let totals: Tensor<Real, F32, 1> = (&positions)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    for i in 1..=3 {
        assert_eq!(
            totals.read_component(Flat(i))?,
            scalar!(Real, F32, 12002.0)?
        );
    }
    if Runtime::devices()?.is_empty() {
        let mut v = a;
        let fail = (&mut v)
            .result_in(SAME_OBJ)
            .execute_on(GPU)
            .scalar_addition(&a)
            .unwrap_err();
        assert_eq!(fail.reason, Reason::NoKernel);
        assert_eq!(fail.operation, "scalar_addition");
        assert_eq!(v, a);
        let restored = v
            .result_in(SAME_OBJ)
            .execute_on(GPU)
            .convert(F64)
            .unwrap_err()
            .input;
        assert_eq!(restored, a);
    }
    Ok(())
}
