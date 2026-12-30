//! A fresh process exercises the complete startup transition.
use wishbone::*;
#[test]
fn setup_once_and_measure_only_actual_calls() -> Result<()> {
    assert_eq!(
        Runtime::current().unwrap_err().reason,
        Reason::NotInitialized
    );
    assert_eq!(
        scalar!(Real, I8, 1).unwrap_err().reason,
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
    let attempts: Vec<_> = (0..8)
        .map(|_| std::thread::spawn(|| Runtime::setup(RuntimeConfig::default())))
        .collect();
    let mut wins = 0;
    for attempt in attempts {
        match attempt.join().unwrap() {
            Ok(rt) => {
                assert!(std::ptr::eq(rt, Runtime::current()?));
                wins += 1;
            }
            Err(e) => assert_eq!(e.reason, Reason::AlreadyInitialized),
        }
    }
    assert_eq!(wins, 1);
    let rt = Runtime::current()?;
    assert!(rt.configure(bad).is_err());
    assert_eq!(rt.statistics().config(), RuntimeConfig::default());
    rt.configure(RuntimeConfig {
        collection: Collection::TRACE,
        trace_capacity: 2,
        ..Default::default()
    })?;
    let before = rt.statistics();
    let mut x = scalar!(Real, I8, 120)?;
    let error = (&mut x)
        .result_in(SAME_OBJ)
        .add(&scalar!(Real, I8, 5)?)?
        .add(&scalar!(Real, I8, 3)?)
        .unwrap_err();
    assert_eq!((error.operation, error.reason), ("add", Reason::Overflow));
    assert_eq!(x, scalar!(Real, I8, 125)?);
    (&mut x)
        .result_in(SAME_OBJ)
        .subtract(&scalar!(Real, I8, 1)?)?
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
        ..Default::default()
    })?;
    assert_eq!(
        (&x).result_in(NEW_OBJ)
            .divide(&scalar!(Real, I8, 0)?)
            .unwrap_err()
            .reason,
        Reason::DivisionByZero
    );
    let gap = rt.statistics().since(&now)?;
    assert!(gap.incomplete());
    assert_eq!(gap.operations().count(), 0);
    Ok(())
}
