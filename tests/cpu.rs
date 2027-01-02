//! Check worker independence, path reporting and atomicity without timing assertions.
use rayon::ThreadPoolBuilder;
use wishbone::{Reason, Result, prelude::*, runtime::*, serialization::*};

fn bytes(x: &dyn Capture) -> Result<Vec<u8>> {
    Ok(Dataset::new([("x", x)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?
        .parts()
        .regions["x"]
        .bytes()
        .to_vec())
}
#[test]
fn ordered_kernels_across_pools() -> Result<()> {
    let runtime = (RuntimeConfig {
        bitwise: true,
        collection: Collection::TRACE,
        ..Runtime::DEFAULT.log_from(NORMAL)
    })
    .start()?;
    let n = 32_771;
    let axis = Axis::new(n, None);
    let a = scalar!(Real, F64, 1.5);
    let b = scalar!(Real, F64, -2.0);
    let z = scalar!(Real, F64, -0.0);
    let small = scalar!(Real,F64,bits 1);
    let data: Vec<_> = [a, b, z, small].into_iter().cycle().take(n).collect();
    let x = Tensor::new([axis.clone()], Values(data))?;
    let y = Tensor::new([axis.clone()], Values(vec![b; n]))?;
    let row = Axis::new(67, None);
    let inner = Axis::new(35, None);
    let col = Axis::new(17, None);
    let huge = scalar!(Real, F64, 1.0e20);
    let negative = scalar!(Real, F64, -1.0e20);
    let inputs: Vec<_> = [huge, a, negative, b, a]
        .into_iter()
        .cycle()
        .take(67 * 35)
        .collect();
    let left = Matrix::new(row, inner.clone(), Values(inputs), Property::GENERAL)?;
    let right = Matrix::new(inner, col, Values(vec![b; 35 * 17]), Property::GENERAL)?;
    let mut reference = None;
    for threads in [1, 2, 4] {
        let threads = threads.min(Runtime::current()?.resources().ceiling);
        let pool = ThreadPoolBuilder::new()
            .num_threads(threads)
            .build()
            .unwrap();
        let before = runtime.statistics();
        let (t, m) = pool.install(|| -> Result<_> {
            let t = (&x)
                .result_in(NEW_OBJ)
                .scalar_multiplication(&b)?
                .componentwise_addition(&y, Pairing::ALIGNED)?
                .finish();
            let m = (&left)
                .result_in(NEW_OBJ)
                .matrix_multiplication(&right, Pairing::ALIGNED)?
                .finish();
            Ok((t, m))
        })?;
        let interval = runtime.statistics().since(&before)?;
        assert_eq!(interval.events().count(), 3);
        for event in interval.events() {
            assert!(event.simd);
            assert_eq!(event.parallel, threads > 1);
            assert!((1..=threads).contains(&event.workers));
        }
        assert!(
            interval
                .operations()
                .all(|(_, _, _, r)| r.simd == 1 && r.parallel == u64::from(threads > 1))
        );
        assert_eq!(t.read_component(Flat(1))?, scalar!(Real, F64, -5.0));
        assert_eq!(t.read_component(Flat(n))?, b);
        // In canonical order, each block cancels the preceding small residual.
        for i in 1..=67 * 17 {
            assert_eq!(m.read_component(Flat(i))?, scalar!(Real, F64, 1.0));
        }
        let actual = (bytes(&t)?, bytes(&m)?);
        if let Some(expected) = &reference {
            assert_eq!(expected, &actual);
        } else {
            reference = Some(actual);
        }
    }

    // Ordinary calls also work without an explicitly installed pool.
    let automatic = (&x)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&b)?
        .componentwise_addition(&y, Pairing::ALIGNED)?
        .finish();
    let last = runtime.statistics().events().last().unwrap().clone();
    assert_eq!(last.parallel, rayon::current_num_threads() > 1);
    assert!(last.simd);
    assert_eq!(bytes(&automatic)?, reference.unwrap().0);

    let pool = ThreadPoolBuilder::new().num_threads(3).build().unwrap();
    let one = scalar!(Real, I8, 1);
    let large = scalar!(Real, I8, 127);
    let mut values = vec![one; n];
    values[7000] = large;
    values[19000] = large;
    let mut checked = Tensor::new([axis.clone()], Values(values))?;
    let original = bytes(&checked)?;
    let err = pool.install(|| {
        (&mut checked)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&large)
            .unwrap_err()
    });
    assert_eq!(err.coordinate, [7001]);
    assert_eq!(err.reason, Reason::Overflow);
    assert_eq!(original, bytes(&checked)?);
    let unit = scalar!(Real,F16,bits 0x3c00);
    let short = Tensor::new([axis.clone()], Values(vec![unit; n]))?;
    let _result = pool
        .install(|| (&short).result_in(NEW_OBJ).scalar_multiplication(&unit))?
        .finish();
    let last = runtime.statistics().events().last().unwrap().clone();
    assert!(last.parallel && last.emulated && !last.simd);

    let unit = scalar!(Real, F32, 1.0);
    let mut floats = Tensor::new([axis], Values(vec![unit; n]))?;
    let original = floats.describe().storage.id;
    pool.install(|| {
        (&mut floats)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&scalar!(Real, F32, 2.0))
            .map(|r| r.finish())
    })?;
    let last = runtime.statistics().events().last().unwrap().clone();
    assert!(last.parallel && last.simd);
    assert_eq!(floats.describe().storage.id, original);
    assert_eq!(floats.read_component(Flat(n))?, scalar!(Real, F32, 2.0));
    Ok(())
}
