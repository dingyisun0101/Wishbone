//! Exact domains, conditional signs, interval endpoints and atomic publication.
use wishbone::{Category, Reason, Result, prelude::*, runtime::*, serialization::*};

#[test]
fn roots_intervals_and_formulas() -> Result<()> {
    Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(2))
        .execute_on(CPU)
        .start()?;
    let zero = scalar!(Real, F64, 0.)?;
    let neg_zero = scalar!(Real, F64, -0.)?;
    let one = scalar!(Real, F64, 1.)?;
    let two = scalar!(Real, F64, 2.)?;
    let m = scalar!(Real, F64, -1.)?;
    let four = scalar!(Real, F64, 4.)?;
    let i = scalar!(Complex, F64, 3., 4.)?;
    assert_eq!(
        (&i).result_in(NEW_OBJ).square_root()?.finish(),
        scalar!(Complex, F64, 2., 1.)?
    );
    assert_eq!(
        (&i).result_in(NEW_OBJ).magnitude()?.finish(),
        scalar!(Real, F64, 5.)?
    );
    assert_eq!(
        (&i).result_in(NEW_OBJ).squared_magnitude()?.finish(),
        scalar!(Real, F64, 25.)?
    );
    assert_eq!(
        scalar!(Complex, F64, -4., -0.)?
            .result_in(SAME_OBJ)
            .square_root()?
            .finish(),
        scalar!(Complex, F64, 0., -2.)?
    );
    let huge = scalar!(Real,F64,bits 0x7fefffffffffffff)?;
    let tiny = scalar!(Real,F64,bits 1)?;
    assert_eq!((&huge).result_in(NEW_OBJ).hypotenuse(&tiny)?.finish(), huge);
    assert!(huge.has_odd_reflection_count(&zero, &tiny)?);
    assert_eq!(
        (&huge)
            .result_in(NEW_OBJ)
            .reflection_into_interval(&zero, &tiny)?
            .finish(),
        zero
    );
    assert_eq!(
        (&zero)
            .result_in(NEW_OBJ)
            .next_down()?
            .next_up()?
            .next_up()?
            .finish(),
        tiny
    );
    for (v, y, odd) in [
        (scalar!(Real, F64, -4.)?, zero, false),
        (scalar!(Real, F64, -2.)?, two, true),
        (m, one, true),
        (zero, zero, false),
        (two, two, false),
        (scalar!(Real, F64, 3.)?, one, true),
        (four, zero, true),
        (scalar!(Real, F64, 5.)?, one, false),
    ] {
        assert_eq!(v.has_odd_reflection_count(&zero, &two)?, odd);
        assert_eq!(
            v.result_in(SAME_OBJ)
                .reflection_into_interval(&zero, &two)?
                .finish(),
            y
        );
    }
    let zero32 = scalar!(Real, F32, 0.)?;
    let one32 = scalar!(Real, F32, 1.)?;
    for (x, y) in [
        (scalar!(Real,F32,bits 0xb2800000)?, zero32),
        (scalar!(Real,F32,bits 0xb3000000)?, zero32),
        (
            scalar!(Real,F32,bits 0xb3400000)?,
            scalar!(Real,F32,bits 0x3f7fffff)?,
        ),
        (one32, zero32),
    ] {
        assert_eq!(
            x.result_in(SAME_OBJ)
                .periodic_representative(&zero32, &one32)?
                .finish(),
            y
        );
    }
    let neg = (&neg_zero)
        .result_in(NEW_OBJ)
        .minimum(&zero)?
        .periodic_representative(&zero, &one)?
        .square_root()?
        .finish();
    let s = Dataset::new([("x", &neg)], Metadata::new())?.serialize(Purpose::ARCHIVE)?;
    assert_eq!(s.parts().regions["x"].bytes(), &(-0.0f64).to_le_bytes());
    assert!(!scalar!(Real,F64,bits 0x7ff0000000000000)?.is_finite());
    assert!(!scalar!(Complex,F64,bits 0,0x7ff8000000000000)?.is_finite());
    assert_eq!(
        scalar!(Real, F64, 2.5)?
            .result_in(SAME_OBJ)
            .round()?
            .finish(),
        two
    );
    assert_eq!(
        scalar!(Real, F64, -1.5)?
            .result_in(SAME_OBJ)
            .round()?
            .finish(),
        scalar!(Real, F64, -2.)?
    );
    assert_eq!(
        (&one)
            .result_in(NEW_OBJ)
            .natural_logarithm()?
            .exponential()?
            .finish(),
        one
    );
    assert_eq!((&m).result_in(NEW_OBJ).power(&two)?.finish(), one);
    assert!((&zero).result_in(NEW_OBJ).power(&neg_zero).is_err());
    let n = scalar!(Real, I8, -128)?;
    assert_eq!(
        n.result_in(SAME_OBJ).magnitude().unwrap_err().error.reason,
        Reason::Overflow
    );
    assert_eq!(
        n.result_in(SAME_OBJ)
            .euclidean_remainder(&scalar!(Real, I8, -1)?)?
            .finish(),
        scalar!(Real, I8, 0)?
    );
    let max = scalar!(Real, U128, 0xffffffffffffffffffffffffffffffff)?;
    assert_eq!(
        max.result_in(SAME_OBJ).integer_square_root()?.finish(),
        scalar!(Real, U128, 0xffffffffffffffff)?
    );
    assert_eq!(
        max.result_in(SAME_OBJ)
            .square_root()
            .unwrap_err()
            .error
            .reason,
        Reason::NonIntegral
    );
    assert_eq!(
        scalar!(Complex, I8, 3, 4)?
            .result_in(SAME_OBJ)
            .square_root()?
            .finish(),
        scalar!(Complex, I8, 2, 1)?
    );
    assert_eq!(
        scalar!(Real,F16,bits 0x4400)?
            .result_in(SAME_OBJ)
            .square_root()?
            .finish(),
        scalar!(Real,F16,bits 0x4000)?
    );
    assert_eq!(
        scalar!(Real,F128,bits 0x40010000000000000000000000000000)?
            .result_in(SAME_OBJ)
            .square_root()?
            .finish(),
        scalar!(Real,F128,bits 0x40000000000000000000000000000000)?
    );
    let mut t = Tensor::new([Axis::new(3, None, None)?], Values([four, m, one]))?;
    let err = (&mut t)
        .result_in(SAME_OBJ)
        .map(|x| x.square_root())
        .unwrap_err();
    assert_eq!(
        (err.category, err.coordinate),
        (Category::Arithmetic, vec![2])
    );
    assert_eq!(t.read_component(Flat(1))?, four);
    (&mut t)
        .result_in(SAME_OBJ)
        .map(|x| x.magnitude().square_root().clamp(&one, &two))?
        .finish();
    assert_eq!(t.read_component(Flat(1))?, two);
    assert_eq!(t.read_component(Flat(2))?, one);
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an admitted CUDA partition"]
fn device_functions_and_recovery() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(4))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(RAM, gib(8))
        .limit(VRAM, per_device(gib(8)))
        .collect(TRACE)
        .execute_on(GPU)
        .start()?;
    let one = scalar!(Real, F64, 1.)?;
    let zero = scalar!(Real, F64, 0.)?;
    let two = scalar!(Real, F64, 2.)?;
    let four = scalar!(Real, F64, 4.)?;
    let bad = scalar!(Real, F64, -1.)?;
    let before = rt.statistics();
    assert_eq!((&four).result_in(NEW_OBJ).square_root()?.finish(), two);
    assert_eq!(
        (&one)
            .result_in(NEW_OBJ)
            .natural_logarithm()?
            .exponential()?
            .squared_magnitude()?
            .finish(),
        one
    );
    assert_eq!((&two).result_in(NEW_OBJ).power(&two)?.finish(), four);
    assert_eq!(
        bad.result_in(SAME_OBJ).square_root().unwrap_err().input,
        bad
    );
    assert_eq!(
        (&one)
            .result_in(NEW_OBJ)
            .periodic_representative(&zero, &two)
            .unwrap_err()
            .category,
        Category::Unsupported
    );
    let mut t = Tensor::new([Axis::new(3, None, None)?], Values([four, bad, one]))?;
    let err = (&mut t)
        .result_in(SAME_OBJ)
        .map(|x| x.square_root())
        .unwrap_err();
    assert_eq!(
        (err.category, err.coordinate),
        (Category::Arithmetic, vec![2])
    );
    assert_eq!(t.read_component(Flat(1))?, four);
    (&mut t)
        .result_in(SAME_OBJ)
        .map(|x| x.magnitude().square_root().clamp(&one, &two))?
        .finish();
    assert_eq!(t.read_component(Flat(1))?, two);
    assert_eq!(t.read_component(Flat(2))?, one);
    let a = scalar!(Real, F32, 3.)?;
    let b = scalar!(Real, F32, 4.)?;
    assert_eq!(
        (&a).result_in(NEW_OBJ).hypotenuse(&b)?.finish(),
        scalar!(Real, F32, 5.)?
    );
    let z = scalar!(Real, F32, 0.)?;
    assert_eq!(
        (&z).result_in(NEW_OBJ).next_up()?.finish(),
        scalar!(Real,F32,bits 1)?
    );
    assert!(
        rt.statistics()
            .since(&before)?
            .events()
            .filter(|e| e.device.is_some())
            .count()
            >= 6
    );
    Ok(())
}
