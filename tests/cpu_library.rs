//! Borrow real and complex components directly. Ordered products must retain
//! Wishbone's original reduction order even after a library dispatch.
use wishbone::prelude::*;

#[test]
fn native_products_respect_policy_and_resource_limits() -> Result<()> {
    let workers = std::thread::available_parallelism().unwrap().get().min(3);
    let rt = Runtime::DEFAULT
        .execute_on(CPU)
        .limit(CPU, threads(workers))
        .collect(TRACE)
        .start()?;
    let a = Axis::new(2, None, None)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let x = scalar!(Complex, F64, 1.0, 0.0)?;
    let y = scalar!(Complex, F64, 2.0, 0.0)?;
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let m = Matrix::new(a.clone(), a, Values([x, i, z, y]), Property::GENERAL)?;
    let doubled = (&m).result_in(NEW_OBJ).multiply(&m, ALIGNED)?.finish();
    assert!(rt.statistics().events().last().unwrap().faer);
    assert_eq!(doubled.read(Address::flat(1))?, x);
    assert_eq!(
        doubled.read(Address::flat(2))?,
        scalar!(Complex, F64, 0.0, 3.0)?
    );
    assert_eq!(doubled.read(Address::flat(3))?, z);
    assert_eq!(
        doubled.read(Address::flat(4))?,
        scalar!(Complex, F64, 4.0, 0.0)?
    );

    let width = 96;
    let axis = Axis::new(width, None, None)?;
    let unit = scalar!(Real, F32, 1.0)?;
    let b = Matrix::new(
        axis.clone(),
        axis,
        Values(vec![unit; width * width]),
        Property::GENERAL,
    )?;
    let before = rt.statistics();
    let out = (&b).result_in(NEW_OBJ).multiply(&b, ALIGNED)?.finish();
    let delta = rt.statistics().since(&before)?;
    assert_eq!(
        delta.operations().map(|(_, _, _, r)| r.faer).sum::<u64>(),
        1
    );
    let event = delta.events().last().unwrap();
    assert!(event.faer && !event.blas && event.device.is_none());
    assert_eq!(event.parallel, workers > 1);
    assert!(event.workers <= workers);
    assert_eq!(
        out.read(Address::flat(width * width))?,
        scalar!(Real, F32, 96.0)?
    );
    rt.configure(RuntimeConfig {
        bitwise: true,
        ..rt.statistics().config()
    })?;
    let ordered = (&b).result_in(NEW_OBJ).multiply(&b, ALIGNED)?.finish();
    assert!(!rt.statistics().events().last().unwrap().faer);
    for p in [1, 35, width * width] {
        assert_eq!(ordered.read(Address::flat(p))?, out.read(Address::flat(p))?);
    }
    Ok(())
}
