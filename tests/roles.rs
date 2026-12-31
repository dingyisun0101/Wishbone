//! A role determines the mathematical axes independently of the input's axis order.
use wishbone::{
    Reason, Result,
    prelude::*,
    runtime::*,
    storage::{Exceptions, Layout},
};
#[test]
fn named_axes_and_reordered_roles() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let xy = Axis::new(2, None, Some("component"))?;
    let p = Axis::new(3, None, Some("particle"))?;
    let (z, a, b, c, d, e, f) = (
        scalar!(Real, I16, 0)?,
        scalar!(Real, I16, 1)?,
        scalar!(Real, I16, 2)?,
        scalar!(Real, I16, 3)?,
        scalar!(Real, I16, 4)?,
        scalar!(Real, I16, 5)?,
        scalar!(Real, I16, 6)?,
    );
    let mut data = Tensor::new([xy.clone(), p.clone()], Values([a, b, c, d, e, f]))?;
    let id = data.describe().storage.id;
    let permuted = data.permute(["particle", "component"], Access::READ)?;
    assert_eq!(permuted.read_component(Canonical([2, 1]))?, b);
    let sum: Tensor<_, _, 1> = (&data)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, ["particle"])?
        .finish();
    assert_eq!(sum.read_component(Flat(1))?, f);
    let mut m = Matrix::borrow(
        (&mut data).permute([1, 2], Access::WRITE)?,
        [Role::COLUMN, Role::ROW],
        Property::GENERAL,
    )?;
    assert_eq!(m.describe().tensor.shape, [3, 2]);
    m.write_component(Canonical([2, 1]), z)?;
    assert_eq!(data.read_component(Canonical([1, 2]))?, z);
    let err =
        Matrix::from_tensor(data, [Role::COLUMN, Role::ROW], Property::SYMMETRIC).unwrap_err();
    assert_eq!(err.input.describe().storage.id, id);
    assert_eq!(err.input.describe().shape, [2, 3]);
    let m = Matrix::from_tensor(err.input, [Role::COLUMN, Role::ROW], Property::GENERAL).unwrap();
    assert_eq!(m.describe().tensor.storage.id, id);
    assert_eq!(m.read_component(Canonical([3, 2]))?, f);
    let particles = Axis::new(32, None, Some("particle"))?;
    let mut t = Tensor::new([xy.clone(), particles], Exceptions(z, vec![(35, b)]))?;
    let id = t.describe().storage.id;
    let view = (&mut t).permute([1, 2], Access::WRITE)?;
    let mut family = Family::<Vector<Real, I16>>::borrow(view, [Role::COMPONENT, Role::MEMBER])?;
    (&mut family)
        .borrow_member(Canonical([1]), Access::WRITE)?
        .write_component(Flat(1), a)?;
    let family =
        Family::<Vector<Real, I16>>::from_tensor(t, [Role::COMPONENT, Role::MEMBER]).unwrap();
    assert_eq!(family.describe().storage.id, id);
    assert_eq!(family.describe().storage.layout, Layout::Sparse);
    assert_eq!(
        family
            .borrow_member(Canonical([3]), Access::READ)?
            .read_component(Flat(2))?,
        b
    );
    assert_eq!(
        family
            .borrow_member(Canonical([1]), Access::READ)?
            .read_component(Flat(1))?,
        a
    );
    let full: Vector<Real, I16> = (&family)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, ["particle"])?
        .finish();
    assert_eq!(full.read_component(Flat(2))?, b);
    let square = Tensor::new(
        [xy.clone(), Axis::new(2, None, Some("j"))?],
        Values([a, b, c, d]),
    )?;
    let diagonal: Scalar<_, _> = (&square)
        .result_in(NEW_OBJ)
        .trace(("component", "j"), Pairing::ALIGNED)?
        .finish();
    assert_eq!(diagonal, e);
    let lhs = Tensor::new([xy.clone()], Values([a, b]))?;
    let repeated_lhs = lhs.broadcast([p.clone(), xy.clone()], ["component"])?;
    assert_eq!(repeated_lhs.read_component(Canonical([3, 2]))?, b);
    let y = IndexSet::new(["x", "y"])?;
    let other = Tensor::new(
        [Axis::new(2, Some((&y, y.members().to_vec())), Some("y"))?],
        Values([c, d]),
    )?;
    let paired: Scalar<_, _> = (&lhs)
        .result_in(NEW_OBJ)
        .tensor_contraction(
            &other,
            [(
                "component",
                "y",
                Pairing::correspondence(vec![(1, vec![2, 1])]),
            )],
        )?
        .finish();
    assert_eq!(paired, scalar!(Real, I16, 10)?);
    let repeated = Tensor::new([p.clone(), p], Fill(a))?;
    assert_eq!(
        (&repeated)
            .result_in(NEW_OBJ)
            .reduce::<Tensor<_, _, 1>>(Reduction::SUM, ["particle"])
            .unwrap_err()
            .reason,
        Reason::Duplicate
    );
    Ok(())
}
