//! The first invalid logical entry wins even if another partition finishes first.
use wishbone::{Category, Reason, prelude::*, runtime::*};

fn exercise() -> wishbone::Result<()> {
    let four = scalar!(Real, F64, 4.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let axis = Axis::new(3, None, None)?;
    for zero in [scalar!(Real, F64, 0.0)?, scalar!(Real, F64, -0.0)?] {
        let err = (&four)
            .result_in(NEW_OBJ)
            .scalar_division(&zero)
            .unwrap_err();
        assert_eq!(
            (err.category, err.reason),
            (Category::Arithmetic, Reason::DivisionByZero),
            "{err:?}"
        );
        let mut x = Tensor::new([axis.clone()], Values([four, two, four]))?;
        let y = Tensor::new([axis.clone()], Values([two, zero, two]))?;
        let e = (&mut x)
            .result_in(SAME_OBJ)
            .componentwise_division(&y, Pairing::ALIGNED)
            .unwrap_err();
        assert_eq!(e.reason, Reason::DivisionByZero);
        assert_eq!(e.coordinate, [2]);
        for (i, v) in [four, two, four].into_iter().enumerate() {
            assert_eq!(x.read_component(Flat(i + 1))?, v);
        }
        let e = (&x)
            .result_in(NEW_OBJ)
            .componentwise_division(&y, Pairing::ALIGNED)
            .unwrap_err();
        assert_eq!(e.coordinate, [2]);
        let e = (&mut x)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&two)?
            .scalar_division(&zero)
            .unwrap_err();
        assert_eq!(e.coordinate, [1]);
        assert_eq!(x.read_component(Flat(2))?, four);
        let e = (&mut x)
            .result_in(SAME_OBJ)
            .map(|a| a.scalar_division(&zero))
            .unwrap_err();
        assert_eq!(e.reason, Reason::DivisionByZero);
        assert_eq!(x.read_component(Flat(2))?, four);
    }
    let inf = scalar!(Real,F64,bits 0x7ff0000000000000)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let mut left = Tensor::new([axis.clone()], Values([four, zero, two]))?;
    let right = Tensor::new([axis.clone()], Values([two, inf, four]))?;
    let err = (&mut left)
        .result_in(SAME_OBJ)
        .componentwise_multiplication(&right, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(
        (err.reason, err.coordinate),
        (Reason::UndefinedProduct, vec![2])
    );
    assert_eq!(left.read_component(Flat(1))?, four);
    assert_eq!(left.read_component(Flat(2))?, zero);
    let err = (&right)
        .result_in(NEW_OBJ)
        .map(|x| x.scalar_multiplication(&zero))
        .unwrap_err();
    assert_eq!(
        (err.reason, err.coordinate),
        (Reason::UndefinedProduct, vec![2])
    );
    let c = scalar!(Complex, F64, 1.0, 2.0)?;
    let zero = scalar!(Complex, F64, -0.0, 0.0)?;
    assert_eq!(
        (&c).result_in(NEW_OBJ)
            .scalar_division(&zero)
            .unwrap_err()
            .reason,
        Reason::DivisionByZero
    );
    let z = scalar!(Real,F16,bits 0x8000)?;
    assert_eq!(
        (&z).result_in(NEW_OBJ)
            .scalar_division(&z)
            .unwrap_err()
            .reason,
        Reason::DivisionByZero
    );
    macro_rules! parallel {
        ($t:ty) => {{
            let n = 65539;
            let axis = Axis::new(n, None, None)?;
            let a = scalar!(Real, $t, 4.0)?;
            let b = scalar!(Real, $t, 2.0)?;
            let zero = scalar!(Real, $t, 0.0)?;
            let mut x = Tensor::new([axis.clone()], Values(vec![a; n]))?;
            for i in [1, 8, 32769, n] {
                let mut divisors = vec![b; n];
                divisors[i - 1] = zero;
                divisors[n - 1] = zero;
                let y = Tensor::new([axis.clone()], Values(divisors))?;
                let err = (&mut x)
                    .result_in(SAME_OBJ)
                    .componentwise_division(&y, Pairing::ALIGNED)
                    .unwrap_err();
                assert_eq!(err.coordinate, [i]);
                for j in [1, i, n] {
                    assert_eq!(x.read_component(Flat(j))?, a);
                }
            }
        }};
    }
    parallel!(F32);
    parallel!(F64);
    Ok(())
}

#[test]
fn invalid_operands_are_atomic() -> wishbone::Result<()> {
    let workers = std::thread::available_parallelism().unwrap().get().min(4);
    Runtime::DEFAULT
        .limit(CPU, threads(workers))
        .execute_on(CPU)
        .start()?;
    exercise()
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "needs an admitted CUDA partition"]
fn invalid_operands_on_device() -> wishbone::Result<()> {
    Runtime::DEFAULT
        .limit(CPU, threads(4))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(RAM, gib(8))
        .limit(VRAM, per_device(gib(8)))
        .execute_on(GPU)
        .start()?;
    exercise()
}
