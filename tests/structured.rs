//! Compare paired declarations against their defining equations.
use wishbone::{Category, Result, prelude::*, runtime::*, serialization::*};
#[test]
fn independent_declarations() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    use Property as P;
    let a = Axis::new(2, None, None)?;
    let z = scalar!(Complex, F64, -0.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let m = scalar!(Complex, F64, 0.0, -1.0)?;
    let mut x = Matrix::new(
        a.clone(),
        a.clone(),
        Values([z, i, m, z]),
        [P::SKEW_SYMMETRIC, P::HERMITIAN, P::ZERO_DIAGONAL],
    )?;
    let before = x.describe().properties;
    assert_eq!(
        x.declare_properties([P::SYMMETRIC, P::ZERO_DIAGONAL])
            .unwrap_err()
            .category,
        Category::Constraint
    );
    assert_eq!(x.describe().properties, before);
    let t = (&x)
        .result_in(NEW_OBJ)
        .transpose(Transpose::PLAIN)?
        .finish();
    assert_eq!(t.describe().properties, before);
    let snapshot = Dataset::new([("x", &x)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    x.write_component(Flat(2), m)?;
    assert_eq!(x.describe().properties, P::ZERO_DIAGONAL);
    assert_eq!(x.read_component(Flat(3))?, m);
    let restored =
        Snapshot::from_parts(snapshot.parts())?.deserialize(Roots::ALL, Restore::READ)?;
    let y = restored.get::<Matrix<Complex, F64>>("x")?;
    assert_eq!(y.describe().properties, before);
    assert_eq!(y.read_component(Flat(2))?, i);
    let roundtrip = Dataset::new([("x", y)], Metadata::new())?.serialize(Purpose::ARCHIVE)?;
    assert_eq!(
        &roundtrip.parts().regions["x"].bytes()[..8],
        &(-0.0_f64).to_le_bytes()
    );
    let min = scalar!(Real, I8, -128)?;
    let zero = scalar!(Real, I8, 0)?;
    assert!(
        Matrix::new(
            a.clone(),
            a.clone(),
            Values([zero, min, min, zero]),
            P::SKEW_SYMMETRIC
        )
        .is_err()
    );
    let u = scalar!(Real, U8, 0)?;
    let v = scalar!(Real, U8, 1)?;
    assert!(
        Matrix::new(
            a.clone(),
            a.clone(),
            Values([u, v, v, u]),
            P::SKEW_SYMMETRIC
        )
        .is_err()
    );
    Matrix::new(a.clone(), a, Fill(u), P::SKEW_SYMMETRIC)?;
    let a = Axis::new(3, None, None)?;
    let choices = [scalar!(Real, I8, -1)?, zero, scalar!(Real, I8, 1)?];
    for mut code in 0..3_usize.pow(9) {
        let entries: [_; 9] = std::array::from_fn(|_| {
            let x = choices[code % 3];
            code /= 3;
            x
        });
        for (triangle, upper) in [(P::UPPER_TRIANGULAR, true), (P::LOWER_TRIANGULAR, false)] {
            let forbidden = |k: usize| if upper { k / 3 > k % 3 } else { k / 3 < k % 3 };
            let strict = entries
                .iter()
                .enumerate()
                .all(|(k, x)| (!forbidden(k) && k / 3 != k % 3) || *x == zero);
            let matrix = || {
                Matrix::new(
                    a.clone(),
                    a.clone(),
                    Values(entries),
                    [triangle, P::ZERO_DIAGONAL],
                )
            };
            assert_eq!(matrix().is_ok(), strict);
            if strict {
                for k in 0..9 {
                    for value in choices {
                        let mut edited = matrix()?;
                        edited.write_component(Flat(k + 1), value)?;
                        let retained = edited.describe().properties;
                        assert_eq!(retained.contains(triangle), !forbidden(k) || value == zero);
                        assert_eq!(
                            retained.contains(P::ZERO_DIAGONAL),
                            k / 3 != k % 3 || value == zero
                        );
                    }
                }
            }
        }
    }
    Ok(())
}
