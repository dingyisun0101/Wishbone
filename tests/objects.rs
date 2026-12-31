//! Common entry kernels must give identical mathematics for both receivers.
use wishbone::{Category, Result, prelude::*, runtime::*, storage::Exceptions};
#[test]
fn matrix_application_and_declarations() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let xy = IndexSet::new(["x", "y"])?;
    let axis = Axis::new(2, Some((&xy, xy.members().to_vec())), None)?;
    let rev = Axis::new(2, Some((&xy, vec![xy.index("y")?, xy.index("x")?])), None)?;
    let (a, b, c, d, z, m) = (
        scalar!(Real, I16, 1)?,
        scalar!(Real, I16, 2)?,
        scalar!(Real, I16, 3)?,
        scalar!(Real, I16, 4)?,
        scalar!(Real, I16, 0)?,
        scalar!(Real, I16, -1)?,
    );
    let mut v = Vector::new(axis.clone(), Values([a, b]))?;
    let rot = Matrix::new(
        axis.clone(),
        axis.clone(),
        Values([z, m, a, z]),
        Property::GENERAL,
    )?;
    let reverse = Matrix::new(
        axis.clone(),
        rev.clone(),
        Values([m, z, z, a]),
        Property::GENERAL,
    )?;
    let changed = Matrix::new(
        rev.clone(),
        axis.clone(),
        Values([a, z, z, m]),
        Property::GENERAL,
    )?;
    let original = v.describe().storage.id;
    for result in [
        (&rot)
            .result_in(NEW_OBJ)
            .matrix_multiplication(&v, Pairing::ALIGNED)?
            .finish(),
        (&v).result_in(NEW_OBJ)
            .matrix_vector_product(&rot, Pairing::ALIGNED)?
            .finish(),
        (&v).result_in(NEW_OBJ)
            .matrix_vector_product(&reverse, Pairing::ALIGNED)?
            .finish(),
    ] {
        assert_eq!(result.read_component(Flat(1))?, scalar!(Real, I16, -2)?);
        assert_eq!(result.read_component(Flat(2))?, a);
        assert_ne!(result.describe().storage.id, original);
    }
    assert!(
        (&mut v)
            .result_in(SAME_OBJ)
            .matrix_vector_product(&changed, Pairing::ALIGNED)
            .is_err()
    );
    (&mut v)
        .result_in(SAME_OBJ)
        .matrix_vector_product(&rot, Pairing::ALIGNED)?
        .finish();
    assert_eq!(v.describe().storage.id, original);
    assert_eq!(v.read_component(Flat(1))?, scalar!(Real, I16, -2)?);
    assert_eq!(v.read_component(Flat(2))?, a);
    let mut symmetric = Matrix::new(axis.clone(), rev, Values([b, a, c, b]), Property::SYMMETRIC)?;
    symmetric.write_component(Canonical([1, 1]), d)?;
    assert_eq!(symmetric.read_component(Canonical([2, 2]))?, b);
    assert_eq!(symmetric.describe().properties, Property::GENERAL);
    assert_eq!(
        symmetric
            .declare_properties(Property::SYMMETRIC)
            .unwrap_err()
            .category,
        Category::Constraint
    );
    let mut diag = Matrix::new(
        axis.clone(),
        axis,
        Values([a, z, z, c]),
        [Property::DIAGONAL, Property::UPPER_TRIANGULAR],
    )?;
    diag.write_component(Canonical([1, 2]), b)?;
    assert_eq!(diag.describe().properties, Property::UPPER_TRIANGULAR);
    let n = Axis::new(3, None, None)?;
    let sparse = Matrix::new(
        n.clone(),
        n.clone(),
        Exceptions(z, vec![(2, b), (7, c)]),
        Property::GENERAL,
    )?;
    let x = Vector::new(n, Values([a, b, c]))?;
    let transpose = sparse.as_tensor();
    let tr = Matrix::borrow(
        transpose.permute([2, 1], Access::READ)?,
        [Role::ROW, Role::COLUMN],
        Property::GENERAL,
    )?;
    let mx = (&sparse)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&x, Pairing::ALIGNED)?
        .finish();
    let tx = (&tr)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&x, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        mx.into_tensor().into_storage().0.iter().collect::<Vec<_>>(),
        [d, z, c]
    );
    assert_eq!(
        tx.into_tensor().into_storage().0.iter().collect::<Vec<_>>(),
        [scalar!(Real, I16, 9)?, b, z]
    );
    let q = Axis::new(1, None, None)?;
    let iv = Vector::new(q.clone(), Fill(scalar!(Complex, F64, 1.0, 1.0)?))?;
    let im = Matrix::new(
        q.clone(),
        q,
        Fill(scalar!(Complex, F64, 0.0, 1.0)?),
        Property::GENERAL,
    )?;
    let value = (&iv)
        .result_in(NEW_OBJ)
        .matrix_vector_product(&im, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        value.read_component(Flat(1))?,
        scalar!(Complex, F64, -1.0, 1.0)?
    );
    let inner = (&iv)
        .result_in(NEW_OBJ)
        .inner_product(&iv, Pairing::ALIGNED, InnerProduct::LEFT)?
        .finish();
    assert_eq!(inner, scalar!(Complex, F64, 2.0, 0.0)?);
    let velocities = Matrix::new(
        Axis::new(2, None, None)?,
        Axis::new(3, None, None)?,
        Values([c, d, z, z, a, z]),
        Property::GENERAL,
    )?;
    let data = velocities.as_tensor();
    let transpose = Matrix::borrow(
        data.permute([2, 1], Access::READ)?,
        [Role::ROW, Role::COLUMN],
        Property::GENERAL,
    )?;
    // Store every other column as padding. Neither operand is contiguous.
    let padded = Tensor::new(
        [Axis::new(2, None, None)?, Axis::new(6, None, None)?],
        Values([c, m, d, m, z, m, z, m, a, m, z, m]),
    )?;
    let rows = padded.borrow_slice::<View<'_, _, _, 2>>(
        Selection([AxisSelection::ALL, AxisSelection::members([1, 3, 5])]),
        Access::READ,
    )?;
    let left = Matrix::borrow(rows.as_view(), [Role::ROW, Role::COLUMN], Property::GENERAL)?;
    let right = Matrix::borrow(rows.as_view(), [Role::COLUMN, Role::ROW], Property::GENERAL)?;
    let strided = (&left)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&right, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        strided
            .into_tensor()
            .into_storage()
            .0
            .iter()
            .collect::<Vec<_>>(),
        [scalar!(Real, I16, 25)?, d, d, a]
    );
    let gram = (&velocities)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&transpose, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        gram.into_tensor()
            .into_storage()
            .0
            .iter()
            .collect::<Vec<_>>(),
        [scalar!(Real, I16, 25)?, d, d, a]
    );
    Ok(())
}
