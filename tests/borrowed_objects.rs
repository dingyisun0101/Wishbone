//! Arithmetic on a borrowed member must only affect that member.
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn update_borrowed_members_and_compute_independent_results() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let member = Axis::new(2, None, Some("member"))?;
    let xy = Axis::new(2, None, Some("component"))?;
    let (z, a, b, m, big) = (
        scalar!(Real, I8, 0)?,
        scalar!(Real, I8, 1)?,
        scalar!(Real, I8, 2)?,
        scalar!(Real, I8, -1)?,
        scalar!(Real, I8, 100)?,
    );
    let mut family: Family<Vector<Real, I8>> =
        Family::new(member.clone(), xy.clone(), Values([b, b, a, big]))?;
    let id = family.describe().storage.id;
    let rotation = Matrix::new(
        xy.clone(),
        xy.clone(),
        Values([z, m, a, z]),
        Property::GENERAL,
    )?;
    let first = family.borrow_member(Canonical([1]), Access::READ)?;
    let second = family.borrow_member(Canonical([2]), Access::READ)?;
    let independent = (&first)
        .result_in(NEW_OBJ)
        .matrix_vector_product(&rotation, Pairing::ALIGNED)?
        .componentwise_addition(&second, Pairing::ALIGNED)?
        .finish();
    assert_eq!(independent.read_component(Flat(1))?, m);
    assert_ne!(independent.describe().storage.id, id);
    let increment = (&first).result_in(NEW_OBJ).copy()?.finish();
    let mut changed = (&mut family).borrow_member(Canonical([1]), Access::WRITE)?;
    (&mut changed)
        .result_in(SAME_OBJ)
        .matrix_vector_product(&rotation, Pairing::ALIGNED)?
        .componentwise_addition(&increment, Pairing::ALIGNED)?
        .scalar_multiplication(&b)?
        .finish();
    assert_eq!(changed.read_component(Flat(1))?, z);
    assert_eq!(changed.read_component(Flat(2))?, scalar!(Real, I8, 8)?);
    let wrong_axis = Matrix::new(
        Axis::new(2, None, Some("different"))?,
        xy.clone(),
        Values([a, z, z, a]),
        Property::GENERAL,
    )?;
    assert!(
        (&mut changed)
            .result_in(SAME_OBJ)
            .matrix_vector_product(&wrong_axis, Pairing::ALIGNED)
            .is_err()
    );
    let mut second = (&mut family).borrow_member(Canonical([2]), Access::WRITE)?;
    let err = (&mut second)
        .result_in(SAME_OBJ)
        .componentwise_multiplication(&increment, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(err.coordinate, [2]);
    assert_eq!(err.owner_coordinate, [2, 2]);
    assert_eq!(family.read_component(Canonical([2, 1]))?, a);
    assert_eq!(family.read_component(Canonical([2, 2]))?, big);
    assert_eq!(
        family.read_component(Canonical([1, 2]))?,
        scalar!(Real, I8, 8)?
    );
    assert_eq!(family.describe().storage.id, id);
    let mut matrices: Family<Matrix<Real, I8>, 3> =
        Family::new(member, [xy.clone(), xy], Values([z, z, z, z, a, z, z, a]))?;
    let mut matrix = (&mut matrices).borrow_member(Canonical([2]), Access::WRITE)?;
    matrix.declare_properties(Property::SYMMETRIC)?;
    let independent = (&matrix)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&b)?
        .finish();
    assert!(
        independent
            .describe()
            .properties
            .contains(Property::SYMMETRIC)
    );
    (&mut matrix)
        .result_in(SAME_OBJ)
        .matrix_multiplication(&rotation, Pairing::ALIGNED)?
        .finish();
    assert_eq!(matrix.describe().properties, Property::GENERAL);
    assert_eq!(matrix.read_component(Flat(2))?, m);
    assert_eq!(matrices.read_component(Canonical([1, 1, 2]))?, z);
    assert_eq!(matrices.read_component(Canonical([2, 2, 1]))?, a);
    Ok(())
}
