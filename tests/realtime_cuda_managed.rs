//! Check that managed CUDA steps respect both grant identity and device budgets.
#![cfg(all(feature = "cuda", feature = "realtime"))]
use wishbone::{Category, prelude::*, realtime::*, runtime::*};
#[test]
#[ignore = "requires a CUDA device that supports the configured SM partition"]
fn task_ownership() -> wishbone::Result<()> {
    let host = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(RAM, mib(128))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(mib(8)))
        .start_managed()?;
    let request = Runtime::DEFAULT.limit(CPU, threads(1)).limit(RAM, mib(64));
    let accelerated = request.limit(GPU, devices(1));
    let a = host.grant(accelerated, ())?;
    let b = host.grant(request, ())?;
    let x = scalar!(Real, F32, 1.);
    let mut step = a.run(|| {
        let input = Tensor::new([Axis::new(600_000, None)], Fill(x))?;
        (&input)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .prepare_realtime()?
            .map(|v| v.additive_inverse())
    })?;
    assert_eq!(step.submit(), Err(StepError::WrongScope));
    b.run(|| {
        let field = Tensor::new([Axis::new(1, None)], Fill(x))?;
        assert!(
            (&field)
                .result_in(NEW_OBJ)
                .execute_on(GPU)
                .prepare_realtime()
                .is_err()
        );
        assert_eq!(step.execute(), Err(StepError::WrongScope));
        Ok(())
    })?;
    a.run(|| {
        let field = Tensor::new([Axis::new(600_000, None)], Fill(x))?;
        let err = (&field)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .prepare_realtime()?
            .map(|v| v)
            .err()
            .unwrap();
        assert_eq!(err.category, Category::Resources);
        let err = (&field)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .map(|v| v.additive_inverse())
            .err()
            .unwrap();
        assert_eq!(err.category, Category::Resources);
        step.submit().unwrap();
        Ok(())
    })?;
    assert_eq!(step.try_complete(), Err(StepError::WrongScope));
    a.run(|| {
        let deadline = std::time::Instant::now() + std::time::Duration::from_secs(5);
        while step.try_complete().unwrap() == Pending {
            assert!(std::time::Instant::now() < deadline);
            std::thread::yield_now();
        }
        assert_eq!(
            step.read_component(Canonical([1])),
            Ok(scalar!(Real, F32, -1.))
        );
        Ok(())
    })?;
    drop(a);
    assert!(host.grant(accelerated, ()).is_err());
    drop(step);
    assert_eq!(host.gpu_usage()?[0].allocated, 0);
    let _reused = host.grant(accelerated, ())?;
    Ok(())
}
