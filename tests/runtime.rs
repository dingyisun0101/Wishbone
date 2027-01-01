//! A fresh process exercises the complete startup transition.
use wishbone::{Reason, Result, prelude::*, runtime::*};
#[test]
fn setup_once_and_measure_only_actual_calls() -> Result<()> {
    assert_eq!(
        Runtime::current().unwrap_err().reason,
        Reason::NotInitialized
    );
    let unit = scalar!(Real, I8, 1);
    assert_eq!(unit, Scalar::multiplicative_identity());
    assert_eq!(
        Runtime::current().unwrap_err().reason,
        Reason::NotInitialized
    );
    let bad = RuntimeConfig {
        memory_budget: 0,
        ..Default::default()
    };
    assert_eq!(
        Runtime::setup(bad).unwrap_err().reason,
        Reason::InvalidPolicy
    );
    let workers = std::thread::available_parallelism().unwrap().get();
    let policy = Runtime::DEFAULT.log_from(NORMAL).limit(CPU, threads(1));
    assert_eq!(
        policy
            .limit(CPU, threads(workers + 1))
            .start()
            .unwrap_err()
            .reason,
        Reason::InvalidPolicy
    );
    assert_eq!(
        Runtime::current().unwrap_err().reason,
        Reason::NotInitialized
    );
    let barrier = std::sync::Barrier::new(8);
    let winner = std::thread::scope(|scope| {
        let attempts: Vec<_> = (1..=8)
            .map(|i| {
                let config = policy.limit(RAM, mib(i));
                let gate = &barrier;
                scope.spawn(move || {
                    gate.wait();
                    (config, config.start())
                })
            })
            .collect();
        let mut winner = None;
        for attempt in attempts {
            match attempt.join().unwrap() {
                (config, Ok(rt)) => {
                    assert!(std::ptr::eq(rt, Runtime::current().unwrap()));
                    assert_eq!(rt.cpu_threads(), 1);
                    assert_eq!(rt.statistics().config(), config);
                    assert!(winner.replace(config).is_none());
                }
                (_, Err(e)) => assert_eq!(e.reason, Reason::AlreadyInitialized),
            }
        }
        winner.unwrap()
    });
    let rt = Runtime::current()?;
    assert!(rt.configure(bad).is_err());
    assert_eq!(rt.statistics().config(), winner);
    rt.configure(RuntimeConfig {
        collection: Collection::TRACE,
        trace_capacity: 2,
        ..winner
    })?;
    let before = rt.statistics();
    let mut x = scalar!(Real, I8, 120);
    let error = (&mut x)
        .result_in(SAME_OBJ)
        .scalar_addition(&scalar!(Real, I8, 5))?
        .scalar_addition(&scalar!(Real, I8, 3))
        .unwrap_err();
    assert_eq!(
        (error.operation, error.reason),
        ("scalar_addition", Reason::Overflow)
    );
    assert_eq!(x, scalar!(Real, I8, 125));
    (&mut x)
        .result_in(SAME_OBJ)
        .scalar_subtraction(&scalar!(Real, I8, 1))?
        .finish();
    let now = rt.statistics();
    let period = now.since(&before)?;
    assert_eq!(period.events().count(), 2);
    assert_eq!(period.dropped(), 1);
    assert_eq!(
        period.operations().map(|(_, _, _, r)| r.calls).sum::<u64>(),
        3
    );
    assert!(before.since(&now).is_err());
    rt.configure(RuntimeConfig {
        collection: Collection::DISABLED,
        ..winner
    })?;
    assert_eq!(
        (&x).result_in(NEW_OBJ)
            .scalar_division(&scalar!(Real, I8, 0))
            .unwrap_err()
            .reason,
        Reason::DivisionByZero
    );
    let gap = rt.statistics().since(&now)?;
    assert!(gap.incomplete());
    assert_eq!(gap.operations().count(), 0);
    // Keep the caller alive while a different thread changes policy.
    // Neither a cached disabled mode nor a cached trace may survive.
    for collection in [Collection::TRACE, Collection::DISABLED, Collection::SUMMARY] {
        std::thread::spawn(move || {
            rt.configure(RuntimeConfig {
                collection,
                ..winner
            })
        })
        .join()
        .unwrap()?;
        let start = rt.statistics();
        let _ = (&x).result_in(NEW_OBJ).scalar_subtraction(&x)?;
        let delta = rt.statistics().since(&start)?;
        assert_eq!(
            delta.events().count(),
            usize::from(collection == Collection::TRACE)
        );
        assert_eq!(
            delta.operations().count(),
            usize::from(collection != Collection::DISABLED)
        );
    }
    Ok(())
}
