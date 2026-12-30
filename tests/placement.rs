//! Local overrides never leak to other calculations or alter destination identity.
use wishbone::prelude::*;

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
                    .add(x, ALIGNED)
                    .unwrap()
                    .scale(&a)
                    .unwrap()
                    .finish();
                assert_eq!(
                    y.read(Address::flat(n)).unwrap(),
                    scalar!(Real, F32, 8.0).unwrap()
                );
            });
        }
    });
    let history = rt.statistics();
    assert!(history.events().all(|e| e.workers <= workers));
    assert_eq!(
        history.events().filter(|e| e.operation == "scale").count(),
        4
    );
    assert_eq!(history.config().execution, AUTOMATIC);
    if Runtime::devices()?.is_empty() {
        let mut v = a;
        let fail = (&mut v)
            .result_in(SAME_OBJ)
            .execute_on(GPU)
            .add(&a)
            .unwrap_err();
        assert_eq!(fail.reason, Reason::NoKernel);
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
