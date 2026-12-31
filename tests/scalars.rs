//! Exact component conversion limits, checked arithmetic and object recovery.
use wishbone::{Category, Reason, Result, prelude::*, runtime::*};
#[test]
fn scalar_contract() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let z = Scalar::<Complex, F64>::new([scalar!(Real, F64, 3.0)?, scalar!(Real, F64, 4.0)?])?;
    let w = scalar!(Complex, F64, 1.0, 2.0)?;
    assert_eq!(
        (&z).result_in(NEW_OBJ).scalar_multiplication(&w)?.finish(),
        scalar!(Complex, F64, -5.0, 10.0)?
    );
    assert_eq!(
        z.result_in(SAME_OBJ).convert(F32)?.finish(),
        scalar!(Complex, F32, 3.0, 4.0)?
    );
    assert_eq!(size_of::<Scalar<Real, I8>>(), 1);
    assert_eq!(size_of::<Scalar<Complex, F64>>(), 16);
    let failed = scalar!(Real, I32, 120)?
        .result_in(SAME_OBJ)
        .convert(I8)?
        .scalar_addition(&scalar!(Real, I8, 5)?)?
        .scalar_addition(&scalar!(Real, I8, 3)?)
        .unwrap_err();
    assert_eq!(failed.input, scalar!(Real, I8, 125)?);
    let x = scalar!(Real, I8, -128)?;
    assert_eq!(
        (&x).result_in(NEW_OBJ)
            .scalar_division(&scalar!(Real, I8, -1)?)
            .unwrap_err()
            .reason,
        Reason::Overflow
    );
    assert_eq!(
        (&x).result_in(NEW_OBJ)
            .scalar_division(&scalar!(Real, I8, 3)?)
            .unwrap_err()
            .reason,
        Reason::NonIntegral
    );
    let x = scalar!(Real, I16, 256)?;
    let err = x.result_in(SAME_OBJ).convert(U8).unwrap_err();
    assert_eq!(err.input, x);
    assert_eq!(err.error.category, Category::Conversion);
    let hi = scalar!(Real, U128, 340282366920938463463374607431768211455)?;
    assert!((&hi).result_in(NEW_OBJ).convert(F32).is_err());
    let wide = (&hi).result_in(NEW_OBJ).convert(F64)?.finish();
    assert!((&wide).result_in(NEW_OBJ).convert(U128).is_err());
    let min = scalar!(Real, I128, -170141183460469231731687303715884105728)?;
    assert_eq!(
        (&min)
            .result_in(NEW_OBJ)
            .convert(F128)?
            .convert(I128)?
            .finish(),
        min
    );
    assert_eq!(
        (&scalar!(Real, I32, 16777217)?)
            .result_in(NEW_OBJ)
            .convert(F32)?
            .finish(),
        scalar!(Real, F32, 16777216.0)?
    );
    assert_eq!(
        (&scalar!(Real, I32, 16777219)?)
            .result_in(NEW_OBJ)
            .convert(F32)?
            .finish(),
        scalar!(Real, F32, 16777220.0)?
    );
    assert_eq!(
        (&scalar!(Real, F64, -2.5)?)
            .result_in(NEW_OBJ)
            .convert(I32)?
            .finish(),
        scalar!(Real, I32, -2)?
    );
    assert!(
        (&scalar!(Real, F64, 255.01)?)
            .result_in(NEW_OBJ)
            .convert(U8)
            .is_err()
    );
    assert_eq!(
        (&scalar!(Real, F64, 1.0)?)
            .result_in(NEW_OBJ)
            .convert(F16)?
            .finish(),
        scalar!(Real,F16,bits 0x3c00)?
    );
    assert_eq!(
        (&scalar!(Real,F8E4M3FN,bits 0x7e)?)
            .result_in(NEW_OBJ)
            .convert(F32)?
            .finish(),
        scalar!(Real, F32, 448.0)?
    );
    let f = scalar!(Real,F128,bits 7)?;
    assert_eq!(
        (&f).result_in(NEW_OBJ)
            .scalar_multiplication(&f)
            .unwrap_err()
            .category,
        Category::Unsupported
    );
    let s = scalar!(Real,F32,bits 0x80000000)?;
    assert_eq!(
        (&s).result_in(NEW_OBJ).convert(F16)?.finish(),
        scalar!(Real,F16,bits 0x8000)?
    );
    Ok(())
}
