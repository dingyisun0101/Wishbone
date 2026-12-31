//! Check the published directed-rounding reference vectors in target steps.
use wishbone::{Result, prelude::*, runtime::*};
macro_rules! check {
    ($t:ty,[$one:literal,$two:literal,$three:literal,$half:literal],$expected:expr,$limits:expr)=>{{
        type S=Scalar<Real,$t>;
        let x=scalar!(Real,$t,bits $one)?;
        let y=scalar!(Real,$t,bits $two)?;
        let z=scalar!(Real,$t,bits $three)?;
        let h=scalar!(Real,$t,bits $half)?;
        let result=[
            (&x).result_in(NEW_OBJ).exponential()?.finish(),
            (&y).result_in(NEW_OBJ).natural_logarithm()?.finish(),
            (&x).result_in(NEW_OBJ).sine()?.finish(),
            (&x).result_in(NEW_OBJ).cosine()?.finish(),
            (&z).result_in(NEW_OBJ).power(&h)?.finish(),
        ];
        let expected:[u128;5]=$expected;
        let limits:[u128;5]=$limits;
        for (i,v) in result.iter().enumerate(){
            let n=expected[i];
            let tol=limits[i];
            assert!((n-tol..=n+tol).any(|b|*v==S::__bits([b]).unwrap()),"{} function {i} {v:?}",stringify!($t));
        }
        let map=Vector::new(Axis::new(2,None,None)?,Values([x,y]))?;
        let exp=(&map).result_in(NEW_OBJ).map(|s|s.exponential())?.finish();
        assert_eq!(exp.read_component(Flat(1))?,result[0]);
    }};
}
fn native() -> Result<()> {
    check!(
        F32,
        [0x3f800000, 0x40000000, 0x40400000, 0x3f000000],
        [0x402df854, 0x3f317218, 0x3f576aa4, 0x3f0a5140, 0x3fddb3d7],
        [2, 1, 2, 2, 4]
    );
    check!(
        F64,
        [
            0x3ff0000000000000,
            0x4000000000000000,
            0x4008000000000000,
            0x3fe0000000000000
        ],
        [
            0x4005bf0a8b145769,
            0x3fe62e42fefa39ef,
            0x3feaed548f090cee,
            0x3fe14a280fb5068c,
            0x3ffbb67ae8584caa
        ],
        [1, 1, 2, 2, 2]
    );
    Ok(())
}
#[test]
fn cpu() -> Result<()> {
    Runtime::DEFAULT.execute_on(CPU).start()?;
    check!(
        F8E4M3FN,
        [0x38, 0x40, 0x44, 0x30],
        [0x43, 0x33, 0x35, 0x31, 0x3e],
        [0, 0, 0, 0, 0]
    );
    check!(
        F8E5M2,
        [0x3c, 0x40, 0x42, 0x38],
        [0x41, 0x3a, 0x3b, 0x38, 0x3f],
        [0, 0, 0, 0, 0]
    );
    check!(
        F16,
        [0x3c00, 0x4000, 0x4200, 0x3800],
        [0x4170, 0x398c, 0x3abb, 0x3853, 0x3eee],
        [1, 1, 1, 1, 1]
    );
    check!(
        BF16,
        [0x3f80, 0x4000, 0x4040, 0x3f00],
        [0x402e, 0x3f31, 0x3f57, 0x3f0a, 0x3fde],
        [1, 1, 1, 1, 1]
    );
    check!(
        F128,
        [
            0x3fff0000000000000000000000000000,
            0x40000000000000000000000000000000,
            0x40008000000000000000000000000000,
            0x3ffe0000000000000000000000000000
        ],
        [
            0x40005bf0a8b1457695355fb8ac404e7a,
            0x3ffe62e42fefa39ef35793c7673007e6,
            0x3ffeaed548f090cee0418dd3d2138a1e,
            0x3ffe14a280fb5068b923848cdb2ed0e3,
            0x3fffbb67ae8584caa73b25742d7078b8
        ],
        [1, 1, 1, 1, 2]
    );
    native()?;
    let p = scalar!(Complex, F64, -1., 0.)?;
    let n = scalar!(Complex, F64, -1., -0.)?;
    let pi = std::f64::consts::PI;
    assert_eq!(
        (&p).result_in(NEW_OBJ).natural_logarithm()?.finish(),
        Scalar::__literal([0., pi])?
    );
    assert_eq!(
        (&n).result_in(NEW_OBJ).natural_logarithm()?.finish(),
        Scalar::__literal([0., -pi])?
    );
    let z = scalar!(Complex, F64, 0., 0.)?;
    assert!((&z).result_in(NEW_OBJ).power(&z).is_err());
    assert!((&z).result_in(NEW_OBJ).natural_logarithm().is_err());
    let x = scalar!(Complex, F64, 3., 4.)?;
    assert_eq!(
        (&x).result_in(NEW_OBJ)
            .power(&scalar!(Complex, F64, 2., 0.)?)?
            .finish(),
        scalar!(Complex, F64, -7., 24.)?
    );
    let r = Axis::new(2, None, None)?;
    let a = Matrix::new(
        r.clone(),
        r.clone(),
        Values([x, n, z, p]),
        Property::GENERAL,
    )?;
    let largest: Scalar<Real, F64> = (&a.as_tensor())
        .result_in(NEW_OBJ)
        .map(|v| v.magnitude())?
        .reduce(Reduction::MAXIMUM, [1, 2])?
        .finish();
    assert_eq!(largest, scalar!(Real, F64, 5.)?);
    let v = Vector::new(
        r,
        Values([scalar!(Complex, I16, 1, 1)?, scalar!(Complex, I16, 5, 0)?]),
    )?;
    assert!((&v).result_in(NEW_OBJ).map(|x| x.magnitude()).is_err());
    let sq = (&v)
        .result_in(NEW_OBJ)
        .map(|x| x.squared_magnitude())?
        .finish();
    assert_eq!(sq.read_component(Flat(1))?, scalar!(Real, I16, 2)?);
    Ok(())
}
#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an admitted CUDA partition"]
fn device() -> Result<()> {
    Runtime::DEFAULT
        .limit(CPU, threads(4))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(8)))
        .limit(RAM, gib(8))
        .execute_on(GPU)
        .start()?;
    native()
}
