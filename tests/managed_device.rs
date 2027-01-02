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
    let admitted = first.statistics();
    assert!(!admitted.incomplete());
    assert_eq!(admitted.operations().count(), 0);
    assert!(host.grant(gpu, ()).is_err());
    let other = host.grant(cfg, ())?;
    let compute = || {
        let x = scalar!(Real, F64, 2.0);
        let t = Tensor::new([Axis::new(512, None)], Values([x; 512]))?;
        let out = (&t)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .scalar_multiplication(&x)?
            .finish();
        assert_eq!(out.read_component(Flat(1))?, scalar!(Real, F64, 4.0));
        Ok(out)
    };
    assert!(other.run(compute).is_err());
    drop(other);
    assert_eq!(first.statistics().since(&admitted)?.operations().count(), 0);
    first.run(|| {
        use wishbone::analysis::{Direction, Fourier, Normalization};
        use wishbone::spatial::Cartesian;
        macro_rules! compare_spectrum {
            ($dtype:ident, $n:literal, $tol:literal, $normalization:expr) => {{
                let axis = Axis::new($n, None);
                let mut plan = Fourier::<$dtype>::new(&axis, $normalization)?;
                let unit = scalar!(Complex, $dtype, 1.0, 0.5);
                let mut data = vec![scalar!(Complex, $dtype, 0.0, 0.0); $n];
                data[1] = unit;
                let z = Vector::new(axis, Values(data))?;
                for direction in [true, false] {
                    let mut execute = |where_| {
                        (&z).result_in(NEW_OBJ)
                            .execute_on(where_)
                            .fourier_transform(
                                &mut plan,
                                if direction {
                                    Direction::Forward
                                } else {
                                    Direction::Inverse
                                },
                            )
                            .map(|out| out.finish())
                    };
                    let a = execute(Execution::Cpu)?;
                    let b = execute(Execution::Gpu)?;
                    let tol = scalar!(Real, $dtype, $tol);
                    for i in 1..=$n {
                        let left = a.read_component(Flat(i))?.components();
                        let right = b.read_component(Flat(i))?.components();
                        for (x, y) in left.into_iter().zip(right) {
                            assert!(x.within_tolerance(&y, tol, tol)?);
                        }
                    }
                }
            }};
        }
        compare_spectrum!(F64, 257, 1e-11, Normalization::Inverse);
        compare_spectrum!(F32, 128, 1e-5, Normalization::Unnormalized);
        let cell = Cartesian::<F64, 3>::new(Some([scalar!(Real, F64, 10.); 3]))?;
        let f = |v| scalar!(Real, F64, v);
        let points: Vec<_> = (0..=257)
            .map(|i| {
                [
                    f(i as f64 * 5.),
                    f((i as f64 - 50.) * 0.125),
                    f(f64::from_bits(i + 1)),
                ]
            })
            .collect();
        let pairs: Vec<_> = (2..=258).map(|i| [i, 1]).collect();
        for space in [cell, Cartesian::new(None)?] {
            let cpu = space.pair_geometry(&points, &pairs, Execution::Cpu)?;
            let gpu = space.pair_geometry(&points, &pairs, Execution::Gpu)?;
            assert_eq!(cpu, gpu);
            assert_eq!(gpu.len(), 257);
        }
        Ok(())
    })?;
    let before = first.statistics();
    let value = first.run(compute)?;
    let interval = first.statistics().since(&before)?;
    let mut products = interval
        .operations()
        .filter(|(_, op, _, _)| *op == "scalar_multiplication");
    let (_, _, _, product) = products.next().expect("missing GPU multiplication");
    assert_eq!((product.calls, product.gpu, product.failures), (1, 1, 0));
    assert!(products.next().is_none());
    drop(first);
    assert!(host.grant(gpu, ()).is_err());
    drop(value);
    host.grant(gpu, ())?.run(compute)?;
    Ok(())
}
