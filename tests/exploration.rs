//! Scheduling probes are actual requests and charge only excess time.
use wishbone::{Result, prelude::*, runtime::*};
#[test]
fn one_execution_and_independent_profiles() -> Result<()> {
    let config = RuntimeConfig {
        collection: TRACE,
        ..Runtime::DEFAULT.log_from(NORMAL).limit(CPU, threads(2))
    };
    let rt = Runtime::setup(config)?;
    let x = scalar!(Real, F64, 3.)?;
    let two = scalar!(Real, F64, 2.)?;
    let mut a = Vector::new(Axis::new(65536, None, None)?, Values(vec![x; 65536]))?;
    let mut b = Vector::new(Axis::new(65536, None, None)?, Values(vec![x; 65536]))?;
    let run = |v: &mut Vector<Real, F64>| -> Result<()> {
        v.result_in(SAME_OBJ).scalar_multiplication(&two)?.finish();
        Ok(())
    };
    for _ in 0..8 {
        run(&mut a)?
    }
    run(&mut b)?;
    assert_eq!(b.read_component(Flat(1))?, scalar!(Real, F64, 6.)?);
    for _ in 0..32 {
        run(&mut a)?
    }
    assert_eq!(
        a.read_component(Flat(65536))?,
        scalar!(Real, F64, 3298534883328.)?
    );
    let stats = rt.statistics();
    let mut calls = stats
        .operations()
        .filter(|(_, op, _, _)| *op == "scalar_multiplication")
        .map(|(_, _, _, r)| (r.calls, r.trials, r.layout_changes))
        .collect::<Vec<_>>();
    calls.sort();
    assert_eq!(calls.len(), 2);
    assert_eq!(calls[0], (1, 0, 0));
    assert_eq!((calls[1].0, calls[1].2), (40, 0));
    assert!((1..=2).contains(&calls[1].1));
    assert_eq!(stats.events().map(|e| e.trials).sum::<u64>(), calls[1].1);
    rt.configure(RuntimeConfig {
        bitwise: true,
        ..config
    })?;
    let start = rt.statistics();
    for _ in 0..16 {
        run(&mut b)?
    }
    assert!(
        rt.statistics()
            .since(&start)?
            .operations()
            .all(|(_, _, _, r)| r.trials == 0)
    );
    Ok(())
}
