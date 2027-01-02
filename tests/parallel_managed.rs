//! Only the host may lend released CPU capacity to another task.
use wishbone::{Result, prelude::*, runtime::*};
#[test]
fn independent_grants_share_a_host() -> Result<()> {
    let host = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(RAM, mib(16))
        .start_managed()?;
    assert!(Runtime::current().is_err());
    let cfg = Runtime::DEFAULT
        .limit(RAM, mib(4))
        .collect(TRACE)
        .log_from(IMPORTANT);
    let a = host.grant(cfg.limit(CPU, threads(2)), ())?;
    a.run(|| {
        let tasks = parallel::map(0..8, |i| {
            assert_eq!(Runtime::current()?.resources().ceiling, 2);
            parallel::join(
                || Ok(i),
                || Vector::new(Axis::new(4, None), Fill(scalar!(Real, F64, 1.0))),
            )
        })?;
        assert_eq!(tasks.len(), 8);
        Ok(())
    })?;
    host.allocation(&a).resize(CPU, threads(1))?.wait()?;
    let b = host.grant(cfg, ())?;
    assert!(host.allocation(&a).resize(CPU, threads(2)).is_err());
    assert_eq!(a.statistics().allocations().failures, 1);
    assert_eq!(b.statistics().allocations().failures, 0);
    drop(b);
    host.allocation(&a).resize(CPU, threads(2))?.wait()?;
    assert_eq!(a.statistics().allocations().changes, 2);
    assert_eq!(a.statistics().allocation_events().count(), 3);
    assert_eq!(host.statistics().allocations().changes, 0);
    drop(a);
    host.grant(cfg.limit(CPU, threads(2)), ())?;
    Ok(())
}
