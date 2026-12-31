//! Fixed row and column order, pivoting, checked intermediates and empty products.
use wishbone::{Category, Reason, Result, prelude::*, runtime::*};

#[test]
fn ordered_determinants() -> Result<()> {
    let rt = Runtime::setup(RuntimeConfig::default())?;
    let axis = |len| Axis::new(len, None, None);
    let a = scalar!(Real, I16, 1)?;
    let b = scalar!(Real, I16, 2)?;
    let c = scalar!(Real, I16, 3)?;
    let d = scalar!(Real, I16, 4)?;
    let z = scalar!(Real, I16, 0)?;
    let integer = Matrix::new(
        axis(3)?,
        axis(3)?,
        Values([z, b, a, b, z, a, a, c, d]),
        Property::GENERAL,
    )?;
    let base = rt.memory_usage().0;
    let det = (&integer).result_in(NEW_OBJ).determinant()?.finish();
    assert_eq!(det, scalar!(Real, I16, -8)?);
    assert_eq!(rt.memory_usage().0, base);
    let permuted = Matrix::new(
        axis(3)?,
        axis(3)?,
        Values([b, z, a, z, b, a, a, c, d]),
        Property::GENERAL,
    )?;
    assert_eq!(
        (&permuted).result_in(NEW_OBJ).determinant()?.finish(),
        scalar!(Real, I16, 8)?
    );
    let singular = Matrix::new(axis(3)?, axis(3)?, Fill(b), Property::GENERAL)?;
    assert_eq!((&singular).result_in(NEW_OBJ).determinant()?.finish(), z);
    let empty = Matrix::new(axis(0)?, axis(0)?, Fill(z), Property::GENERAL)?;
    assert_eq!((&empty).result_in(NEW_OBJ).determinant()?.finish(), a);
    let rect = Matrix::new(axis(2)?, axis(3)?, Fill(z), Property::GENERAL)?;
    assert_eq!(
        (&rect)
            .result_in(NEW_OBJ)
            .determinant()
            .unwrap_err()
            .category,
        Category::Shape
    );
    let big = scalar!(Real, I16, 300)?;
    let overflowing = Matrix::new(
        axis(2)?,
        axis(2)?,
        Values([big, z, z, big]),
        Property::GENERAL,
    )?;
    let err = (&overflowing).result_in(NEW_OBJ).determinant().unwrap_err();
    assert_eq!(
        (err.operation, err.reason),
        ("determinant", Reason::Overflow)
    );
    assert_eq!(overflowing.read_component(Flat(1))?, big);

    let real = (&integer.as_tensor())
        .result_in(NEW_OBJ)
        .convert(F64)?
        .finish();
    let real = Matrix::from_tensor(real, [Role::ROW, Role::COLUMN], Property::GENERAL).unwrap();
    // Partial pivoting introduces thirds. Allow absolute error <= 2^-49,
    // the spacing on the larger-magnitude side of the exact result -8.
    let measured = (&real).result_in(NEW_OBJ).determinant()?.finish();
    let within_bound = [
        scalar!(Real, F64, -8.000000000000002)?,
        scalar!(Real, F64, -8.0)?,
        scalar!(Real, F64, -7.999999999999999)?,
        scalar!(Real, F64, -7.999999999999998)?,
    ];
    assert!(within_bound.contains(&measured), "determinant {measured:?}");
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let a = scalar!(Complex, F64, 1.0, 0.0)?;
    let b = scalar!(Complex, F64, 2.0, 0.0)?;
    let complex = Matrix::new(
        axis(3)?,
        axis(3)?,
        Values([i, z, a, z, b, z, a, z, i]),
        Property::GENERAL,
    )?;
    assert_eq!(
        (&complex).result_in(NEW_OBJ).determinant()?.finish(),
        scalar!(Complex, F64, -4.0, 0.0)?
    );
    Ok(())
}
