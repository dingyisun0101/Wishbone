//! Structural owner and borrow checks, plus the five-site recurrence.
use wishbone::{Category, Reason, Result, prelude::*, runtime::*};
#[test]
fn views_and_field_evolution() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let a = Axis::new(2, None, None)?;
    let b = Axis::new(3, None, None)?;
    let (one, two, three, four, five, sixty_three) = (
        scalar!(Real, I8, 1)?,
        scalar!(Real, I8, 2)?,
        scalar!(Real, I8, 3)?,
        scalar!(Real, I8, 4)?,
        scalar!(Real, I8, 5)?,
        scalar!(Real, I8, 63)?,
    );
    let mut t = Tensor::new(
        [a.clone(), b.clone()],
        Values([one, two, three, sixty_three, four, five]),
    )?;
    let first = Selection([AxisSelection::ALL, AxisSelection::fix(1)]);
    let err = {
        let mut col: ViewMut<_, _, 1> = (&mut t).borrow_slice(first.clone(), Access::WRITE)?;
        (&mut col)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&two)?
            .scalar_multiplication(&two)
            .unwrap_err()
    };
    assert_eq!(
        (
            err.operation,
            err.reason,
            err.coordinate,
            err.owner_coordinate
        ),
        (
            "scalar_multiplication",
            Reason::Overflow,
            vec![2],
            vec![2, 1]
        )
    );
    assert_eq!(t.read_component(Flat(1))?, two);
    assert_eq!(t.read_component(Flat(4))?, scalar!(Real, I8, 126)?);
    let v: View<_, _, 1> = t.borrow_slice(first, Access::READ)?;
    assert!((&v).result_in(NEW_OBJ).scalar_multiplication(&two).is_err());
    let tr = t.permute([2, 1], Access::READ)?;
    let flat = tr.flatten(Access::READ)?;
    let owned = (&t).result_in(NEW_OBJ).permute([2, 1])?.flatten()?.finish();
    for i in 1..=6 {
        assert_eq!(
            owned.read_component(Flat(i))?,
            flat.read_component(Flat(i))?
        )
    }
    assert_eq!(flat.read_component(Flat(2))?, scalar!(Real, I8, 126)?);
    assert!(tr.reshape([b.clone()], Access::READ).is_err());
    let mut edited = (&mut t).permute([2, 1], Access::WRITE)?;
    edited.write_component(Canonical([2, 1]), one)?;
    assert_eq!(t.read_component(Canonical([1, 2]))?, one);
    let row = Tensor::new([b.clone()], Values([one, two, three]))?;
    let mut broadcast = (&row).result_in(NEW_OBJ).broadcast([a, b], [2])?.finish();
    broadcast.write_component(Canonical([1, 2]), three)?;
    assert_eq!(broadcast.read_component(Canonical([2, 2]))?, two);
    assert_eq!(row.read_component(Flat(2))?, two);
    let dup = Selection([AxisSelection::members([1, 1, 3])]);
    let mut dest = (&row).result_in(NEW_OBJ).copy()?.finish();
    assert_eq!(
        dest.write_slice(dup.clone(), &row, Conflict::REJECT)
            .unwrap_err()
            .category,
        Category::Conflict
    );
    assert_eq!(dest.read_component(Flat(1))?, one);
    dest.write_slice(dup, &row, Conflict::SUM)?;
    assert_eq!(dest.read_component(Flat(1))?, three);
    let z = scalar!(Real, F64, 0.0)?;
    let h = scalar!(Real, F64, 0.5)?;
    let y = scalar!(Real, F64, 2.0)?;
    let mut field = Tensor::new(
        [Axis::new(5, None, None)?],
        Values([z, z, scalar!(Real, F64, 4.0)?, z, z]),
    )?;
    for expected in [[z, y, z, y, z], [z, z, y, z, z]] {
        let left = field.borrow_slice::<View<'_, _, _, 1>>(
            Selection([AxisSelection::range(1, 3, 1)]),
            Access::READ,
        )?;
        let right = field.borrow_slice::<View<'_, _, _, 1>>(
            Selection([AxisSelection::range(3, 5, 1)]),
            Access::READ,
        )?;
        let interior = (&left)
            .result_in(NEW_OBJ)
            .componentwise_addition(&right, Pairing::ALIGNED)?
            .scalar_multiplication(&h)?
            .finish();
        field.write_slice(
            Selection([AxisSelection::range(2, 4, 1)]),
            &interior,
            Conflict::REJECT,
        )?;
        for (p, x) in expected.into_iter().enumerate() {
            assert_eq!(field.read_component(Flat(p + 1))?, x)
        }
    }
    Ok(())
}
