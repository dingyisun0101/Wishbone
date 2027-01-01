//! An automatic task can use its exclusive GPU while a CPU task cannot escape.
#![cfg(feature = "cuda")]
use wishbone::{Result, prelude::*, runtime::*};

#[test]
#[ignore = "requires CUDA"]
fn exclusive_device_grant() -> Result<()> {
    let host = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(1)))
        .limit(RAM, mib(32))
        .start_managed()?;
    let cfg = Runtime::DEFAULT
        .limit(CPU, threads(1))
        .limit(RAM, mib(12))
        .log_from(NORMAL);
    let gpu = cfg.limit(GPU, devices(1));
    let first = host.grant(gpu, ())?;
    assert!(first.device().is_some());
    assert!(host.grant(gpu, ()).is_err());
    let other = host.grant(cfg, ())?;
    let compute = || {
        let x = scalar!(Real, F64, 2.0)?;
        let t = Tensor::new([Axis::new(512, None, None)?], Values([x; 512]))?;
        let out = (&t)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .scalar_multiplication(&x)?
            .finish();
        assert_eq!(out.read_component(Flat(1))?, scalar!(Real, F64, 4.0)?);
        Ok(out)
    };
    assert!(other.run(compute).is_err());
    drop(other);
    let value = first.run(compute)?;
    drop(first);
    assert!(host.grant(gpu, ()).is_err());
    drop(value);
    host.grant(gpu, ())?.run(compute)?;
    Ok(())
}
