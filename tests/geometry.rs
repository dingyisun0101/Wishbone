//! Hand-derived component order, diagonal identities and stable real-valued norms.
use wishbone::{
    Category, Result,
    prelude::*,
    runtime::*,
    storage::{Exceptions, Layout},
};

#[test]
fn vectors_and_matrices_follow_logical_axes() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let (z, a, b, c, d, e) = (
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
        scalar!(Real, F64, 3.0)?,
        scalar!(Real, F64, 4.0)?,
        scalar!(Real, F64, 5.0)?,
    );
    let basis = IndexSet::new(["x", "y", "z"])?;
    let xyz = Axis::new(3, Some((&basis, basis.members().to_vec())), None)?;
    let reverse = Axis::new(
        3,
        Some((&basis, basis.members().iter().rev().cloned().collect())),
        None,
    )?;
    let mut vx = Vector::new(xyz.clone(), Values([a, z, z]))?;
    let vz = Vector::new(reverse.clone(), Values([a, z, z]))?;
    let vy = (&vz)
        .result_in(NEW_OBJ)
        .cross_product(&vx, Pairing::ALIGNED)?
        .finish();
    assert_eq!(vy.read_component(Flat(2))?, scalar!(Real, F64, -1.0)?);
    (&mut vx)
        .result_in(SAME_OBJ)
        .cross_product(&vz, Pairing::ALIGNED)?
        .finish();
    assert_eq!(vx.read_component(Flat(2))?, scalar!(Real, F64, -1.0)?);
    let p = Axis::new(2, None, Some("particle"))?;
    let mut vectors: Family<Vector<Real, F64>> =
        Family::new(p.clone(), xyz.clone(), Values([c, d, z, z, z, z]))?;
    let lengths: Family<Scalar<Real, F64>, 1> =
        (&vectors).result_in(NEW_OBJ).memberwise_l2_norm()?.finish();
    assert_eq!(lengths.borrow_member(Canonical([1]), Access::READ)?, e);
    let err = (&mut vectors)
        .result_in(SAME_OBJ)
        .memberwise_l2_normalization()
        .unwrap_err();
    assert_eq!(err.coordinate, [2]);
    assert_eq!(vectors.read_component(Flat(1))?, c);
    vectors.write_component(Flat(6), a)?;
    let normalized = (&vectors)
        .result_in(NEW_OBJ)
        .memberwise_l2_normalization()?
        .finish();
    assert_eq!(
        normalized.read_component(Flat(1))?,
        scalar!(Real, F64, 0.6)?
    );
    let y: Family<Vector<Real, F64>> =
        Family::new(p.clone(), xyz.clone(), Values([z, a, z, z, a, z]))?;
    (&mut vectors)
        .result_in(SAME_OBJ)
        .cross_product(&y, Pairing::ALIGNED)?
        .finish();
    assert_eq!(vectors.read_component(Flat(3))?, c);
    assert_eq!(vectors.read_component(Flat(4))?, scalar!(Real, F64, -1.0)?);
    let sparse = Matrix::new(
        xyz.clone(),
        xyz.clone(),
        Exceptions(z, vec![(2, c), (6, d)]),
        Property::UPPER_TRIANGULAR,
    )?;
    assert_eq!((&sparse).result_in(NEW_OBJ).frobenius_norm()?.finish(), e);
    let transpose = (&sparse)
        .result_in(NEW_OBJ)
        .transpose(Transpose::PLAIN)?
        .finish();
    assert_eq!(transpose.describe().properties, Property::LOWER_TRIANGULAR);
    assert_eq!(transpose.describe().tensor.storage.layout, Layout::Sparse);
    assert_eq!(transpose.read_component(Canonical([3, 2]))?, d);
    let m = Matrix::new(
        xyz.clone(),
        reverse.clone(),
        Values([z, z, a, z, b, z, c, z, z]),
        Property::DIAGONAL,
    )?;
    let diagonal = (&m).result_in(NEW_OBJ).diagonal(Pairing::ALIGNED)?.finish();
    assert_eq!(diagonal.read_component(Flat(1))?, a);
    assert_eq!(diagonal.read_component(Flat(3))?, c);
    let matrices: Family<Matrix<Real, F64>, 3> = Family::new(p, [xyz, reverse], Fill(a))?;
    let diagonals: Family<Vector<Real, F64>> = (&matrices)
        .result_in(NEW_OBJ)
        .diagonal(Pairing::ALIGNED)?
        .finish();
    assert_eq!(diagonals.describe().shape, [2, 3]);
    let big = scalar!(Real, F64, 1.0e300)?;
    let t = Tensor::new([Axis::new(2, None, None)?], Values([big, z]))?;
    assert_eq!((&t).result_in(NEW_OBJ).frobenius_norm()?.finish(), big);
    let v = Vector::new(
        Axis::new(1, None, None)?,
        Values([scalar!(Complex, F64, 3.0, 4.0)?]),
    )?;
    assert_eq!((&v).result_in(NEW_OBJ).euclidean_norm()?.finish(), e);
    assert_eq!(
        (&v).result_in(NEW_OBJ)
            .euclidean_normalization()?
            .finish()
            .read_component(Flat(1))?,
        scalar!(Complex, F64, 0.6, 0.8)?
    );
    let i = Tensor::new([Axis::new(1, None, None)?], Fill(scalar!(Real, I32, 1)?))?;
    assert_eq!(
        (&i).result_in(NEW_OBJ)
            .frobenius_norm()
            .unwrap_err()
            .category,
        Category::Unsupported
    );
    Ok(())
}
