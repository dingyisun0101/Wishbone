//! Entry transforms retain dtype and member interpretation until explicit conversion.
use wishbone::{Reason, Result, prelude::*, runtime::*};
#[test]
fn transformations_and_recovery() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let p = Axis::new(2, None, Some("particle"))?;
    let xy = Axis::new(2, None, Some("component"))?;
    let a = scalar!(Real, I16, 2)?;
    let b = scalar!(Real, I16, 4)?;
    let z = scalar!(Real, I16, 0)?;
    let mut x = Tensor::new([p.clone(), xy.clone()], Values([b, a, a, b]))?;
    let other = Tensor::new([p.clone(), xy.clone()], Values([a, b, a, a]))?;
    let err = (&mut x)
        .result_in(SAME_OBJ)
        .componentwise_division(&other, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(err.reason, Reason::NonIntegral);
    assert_eq!(err.coordinate, [1, 2]);
    assert_eq!(x.read_component(Flat(1))?, b);
    let mut row: ViewMut<_, _, 1> = (&mut x).borrow_slice(
        Selection([AxisSelection::fix(1), AxisSelection::ALL]),
        Access::WRITE,
    )?;
    (&mut row)
        .result_in(SAME_OBJ)
        .scalar_division(&a)?
        .additive_inverse()?
        .complex_conjugate()?
        .finish();
    assert_eq!(x.read_component(Flat(1))?, scalar!(Real, I16, -2)?);
    let unsigned = scalar!(Real, U8, 1)?;
    assert_eq!(
        (&unsigned)
            .result_in(NEW_OBJ)
            .additive_inverse()
            .unwrap_err()
            .reason,
        Reason::Overflow
    );
    let v = Vector::new(xy.clone(), Values([a, b]))?;
    let id = v.describe().storage.id;
    let failed = v
        .result_in(SAME_OBJ)
        .convert(I8)?
        .scalar_division(&scalar!(Real, I8, 0)?)
        .unwrap_err();
    assert_eq!(failed.error.reason, Reason::DivisionByZero);
    assert_eq!(failed.input.describe().storage.id, id);
    let v = failed
        .input
        .result_in(SAME_OBJ)
        .convert(I16)?
        .scalar_division(&a)?
        .finish();
    assert_eq!(v.read_component(Flat(2))?, a);
    let matrix = Matrix::new(
        xy.clone(),
        xy.clone(),
        Values([b, z, z, b]),
        Property::DIAGONAL,
    )?;
    let mid = matrix.describe().tensor.storage.id;
    let new = (&matrix)
        .result_in(NEW_OBJ)
        .convert(F32)?
        .additive_inverse()?
        .finish();
    assert_eq!(new.describe().properties, Property::DIAGONAL);
    assert_ne!(new.describe().tensor.storage.id, mid);
    let old = matrix.result_in(SAME_OBJ).convert(F64)?.finish();
    assert_eq!(old.describe().tensor.storage.id, mid);
    let m = (&old)
        .result_in(NEW_OBJ)
        .scalar_division(&scalar!(Real, F64, 2.0)?)?
        .finish();
    assert_eq!(m.read_component(Flat(4))?, scalar!(Real, F64, 2.0)?);
    let mut f: Family<Vector<Real, I16>> = Family::new(p, xy, Values([a, b, b, a]))?;
    let fid = f.describe().storage.id;
    let mut member = (&mut f).borrow_member(Canonical([1]), Access::WRITE)?;
    let converted: Vector<Real, F64> = (&member).result_in(NEW_OBJ).convert(F64)?.finish();
    assert_eq!(converted.read_component(Flat(1))?, scalar!(Real, F64, 2.0)?);
    (&mut member)
        .result_in(SAME_OBJ)
        .scalar_division(&a)?
        .finish();
    let ratios = (&f)
        .result_in(NEW_OBJ)
        .componentwise_division(&f, Pairing::ALIGNED)?
        .finish();
    assert_eq!(ratios.read_component(Flat(1))?, scalar!(Real, I16, 1)?);
    let f: Family<Vector<Real, I8>> = f
        .result_in(SAME_OBJ)
        .convert(I8)?
        .additive_inverse()?
        .finish();
    assert_eq!(f.describe().storage.id, fid);
    let original = f.result_in(SAME_OBJ).convert(U8).unwrap_err().input;
    assert_eq!(original.read_component(Flat(1))?, scalar!(Real, I8, -1)?);
    let big = scalar!(Complex, F64, 1.0e300, 1.0e300)?;
    let tiny = scalar!(Complex, F64, 1.0e-300, 1.0e-300)?;
    // The numerator and denominator may both occupy the subnormal range.
    let least = scalar!(Complex,F64,bits 1,0)?;
    let pair = scalar!(Complex,F64,bits 1,1)?;
    let half = (&least).result_in(NEW_OBJ).scalar_division(&pair)?.finish();
    assert_eq!(half, scalar!(Complex, F64, 0.5, -0.5)?);
    let least32 = scalar!(Complex,F32,bits 1,0)?;
    let pair32 = scalar!(Complex,F32,bits 2,1)?;
    let part = (&least32)
        .result_in(NEW_OBJ)
        .scalar_division(&pair32)?
        .finish();
    assert_eq!(part, scalar!(Complex, F32, 0.4, -0.2)?);
    for value in [big, tiny, pair] {
        let unity = (&value)
            .result_in(NEW_OBJ)
            .complex_conjugate()?
            .complex_conjugate()?
            .scalar_division(&value)?
            .finish();
        assert_eq!(unity, scalar!(Complex, F64, 1.0, 0.0)?);
    }
    Ok(())
}
