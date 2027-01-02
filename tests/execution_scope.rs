//! Admission under a scheduler. Each integration binary starts one process.
use std::sync::Arc;
use wishbone::{Result, prelude::*, runtime::*, serialization::*};
#[test]
fn retained_grants_and_unwinding() -> Result<()> {
    let policy = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(RAM, mib(2))
        .log_from(NORMAL);
    let host = policy.start_managed()?;
    assert!(Runtime::DEFAULT.start().is_err());
    let unit = scalar!(Real, F64, 1.0);
    assert!((&unit).result_in(NEW_OBJ).scalar_addition(&unit).is_err());
    let request = policy.limit(CPU, threads(1)).limit(RAM, mib(1));
    let guard = Arc::new(());
    let weak = Arc::downgrade(&guard);
    let a = host.grant(request, guard)?;
    let b = host.grant(request, ())?;
    // Different grants start with the same counters and policy.
    let start = a.statistics();
    for other in [b.statistics(), host.statistics()] {
        let error = other.since(&start).unwrap_err();
        assert_eq!(error.category, wishbone::Category::Statistics);
        assert_eq!(error.reason, wishbone::Reason::Mismatch);
    }
    assert!(host.grant(request, ()).is_err());
    assert!(a.device().is_none());
    assert!(a.run(|| b.run(|| Ok(()))).is_err());
    assert!(
        std::panic::catch_unwind(std::panic::AssertUnwindSafe(
            || a.run(|| -> Result<()> { panic!("unwind") })
        ))
        .is_err()
    );
    // Unwinding must not re-enable the pre-start arithmetic path.
    assert!(unit.result_in(SAME_OBJ).scalar_addition(&unit).is_err());
    assert!((&unit).result_in(NEW_OBJ).copy().is_err());
    assert!(
        (&unit)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .convert(F32)
            .is_err()
    );
    let z = Scalar::<Complex, F64>::new([unit, unit]);
    assert_eq!(z.components(), [unit, unit]);
    let axis = Axis::new(1, None);
    assert!(Tensor::new([axis], Fill(unit)).is_err());
    a.run(|| {
        assert_eq!(
            (&unit).result_in(NEW_OBJ).scalar_addition(&unit)?.finish(),
            scalar!(Real, F64, 2.0)
        );
        Ok(())
    })?;
    let barrier = std::sync::Barrier::new(2);
    std::thread::scope(|scope| {
        let invoke = |s: &ExecutionScope| {
            s.run(|| {
                barrier.wait();
                let x = scalar!(Real, F64, 2.0);
                let t = Tensor::new([Axis::new(1024, None)], Values(vec![x; 1024]))?;
                let u = (&t).result_in(NEW_OBJ).scalar_multiplication(&x)?.finish();
                assert_eq!(u.read_component(Flat(1))?, scalar!(Real, F64, 4.0));
                assert!(
                    (&t).result_in(NEW_OBJ)
                        .execute_on(GPU)
                        .scalar_multiplication(&x)
                        .is_err()
                );
                Ok(())
            })
        };
        let task = &a;
        let p = scope.spawn(move || invoke(task));
        invoke(&b)?;
        p.join().unwrap()
    })?;
    let after = a.statistics();
    assert!(after.since(&start)?.operations().count() > 0);
    assert!(after.since(&b.statistics()).is_err());
    let n = b.statistics().operations().count();
    let snap = a.run(|| {
        let x = scalar!(Real, F64, 2.0);
        let t = Tensor::new([Axis::new(16, None)], Values([x; 16]))?;
        Dataset::new([("x", &t)], Metadata::new())?.serialize(Purpose::CHECKPOINT)
    })?;
    assert!(n > 0);
    assert_eq!(b.statistics().operations().count(), n);
    assert!(a.memory_usage().0 >= 128);
    drop(a);
    assert!(weak.upgrade().is_some());
    assert!(host.grant(request, ()).is_err());
    drop(snap);
    assert!(weak.upgrade().is_none());
    drop(b);
    let all = host.grant(policy, ())?;
    // Snapshots outlive the grant without holding its resources.
    assert!(all.statistics().since(&start).is_err());
    assert!(after.since(&start)?.operations().count() > 0);
    all.run(|| {
        let x = scalar!(Real, F64, 2.0);
        let t = Tensor::new([Axis::new(65000, None)], Values(vec![x; 65000]))?;
        let u = (&t).result_in(NEW_OBJ).scalar_multiplication(&x)?.finish();
        assert_eq!(u.read_component(Flat(65000))?, scalar!(Real, F64, 4.0));
        Ok(())
    })?;
    Ok(())
}
