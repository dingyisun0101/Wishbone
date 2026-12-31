//! The log threshold filters observations, independently of errors and data.
use wishbone::{Reason, Result, prelude::*, runtime::*, storage::Storage};

#[test]
fn logging_is_inclusive_and_applies_before_publication() -> Result<()> {
    let rt = Runtime::DEFAULT.start()?;
    let default = rt.statistics();
    assert_eq!(default.config().minimum_severity, CRITICAL);
    let one = scalar!(Real, F64, 1.0)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let mut data = Storage::new(16, Fill(zero))?;
    data.write_entry(1, one)?;
    assert_eq!(data.read_entry(1)?, one);
    assert!(rt.statistics().operations().next().is_none());
    assert!(data.read_entry(0).is_err());
    let critical = rt.statistics().since(&default)?;
    assert!(critical.incomplete());
    assert_eq!(
        critical
            .operations()
            .map(|(_, _, _, r)| r.calls)
            .sum::<u64>(),
        1
    );
    assert_eq!(critical.operations().next().unwrap().3.failures, 1);
    assert_eq!(critical.events().count(), 0);

    for (minimum, expected) in [
        (CRITICAL, vec![CRITICAL]),
        (IMPORTANT, vec![IMPORTANT, CRITICAL]),
        (NORMAL, vec![NORMAL, IMPORTANT, CRITICAL]),
    ] {
        rt.configure(
            Runtime::DEFAULT
                .log_from(minimum)
                .collect(TRACE)
                .trace_capacity(3),
        )?;
        let mut x = Storage::new(16, Fill(zero))?;
        let before = rt.statistics();
        assert_eq!(x.read_entry(1)?, zero);
        x.write_entry(1, one)?;
        let err = (&one)
            .result_in(NEW_OBJ)
            .scalar_division(&zero)
            .unwrap_err();
        assert_eq!(err.reason, Reason::DivisionByZero);
        let stats = rt.statistics().since(&before)?;
        assert_eq!(
            stats.events().map(|e| e.severity).collect::<Vec<_>>(),
            expected
        );
        assert_eq!(stats.events().last().unwrap().failure, Some(err.reason));
        assert_eq!(stats.dropped(), 0);
        assert_eq!(
            stats
                .operations()
                .map(|(_, _, _, r)| r.important)
                .sum::<u64>(),
            u64::from(minimum <= IMPORTANT)
        );
        assert_eq!(
            stats
                .operations()
                .map(|(_, _, _, r)| r.failures)
                .sum::<u64>(),
            1
        );
        assert_eq!(
            stats.operations().map(|(_, _, _, r)| r.calls).sum::<u64>(),
            expected.len() as u64
        );
        assert_eq!(stats.incomplete(), minimum != NORMAL);
        assert_eq!(x.read_entry(1)?, one);
    }
    rt.configure(Runtime::DEFAULT.collect(DISABLED).log_from(NORMAL))?;
    let before = rt.statistics();
    assert!(data.read_entry(0).is_err());
    let period = rt.statistics().since(&before)?;
    assert!(period.incomplete());
    assert!(period.operations().next().is_none());
    assert!(period.events().next().is_none());
    Ok(())
}
