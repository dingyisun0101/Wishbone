//! Checked scalar selections and noncontiguous owner/view arithmetic.
use wishbone::{Reason, Result, prelude::*, runtime::*, types::EntryMut};
#[test]
fn fixed_entries_and_strided_calculations() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let two = Axis::new(2, None, None)?;
    let three = Axis::new(3, None, None)?;
    let z = scalar!(Real, I8, 0)?;
    let a = scalar!(Real, I8, 1)?;
    let b = scalar!(Real, I8, 2)?;
    let big = scalar!(Real, I8, 127)?;
    let mut t = Tensor::new([two.clone(), three.clone()], Values([a, b, a, z, b, b]))?;
    let cell = Selection([AxisSelection::fix(2), AxisSelection::fix(1)]);
    let independent: Scalar<_, _> = (&t)
        .result_in(NEW_OBJ)
        .extract_slice(cell.clone())?
        .finish();
    assert_eq!(independent, z);
    let mut entry: EntryMut<_, _> = (&mut t).borrow_slice(cell.clone(), Access::WRITE)?;
    entry.write_component(b)?;
    assert_eq!(entry.read_component()?, b);
    let direct: Scalar<_, _> = t.borrow_slice(cell.clone(), Access::READ)?;
    assert_eq!(direct, b);
    assert!(
        t.borrow_slice::<View<'_, _, _, 1>>(cell, Access::READ)
            .is_err()
    );
    let row = Tensor::new([two.clone()], Values([a, b]))?;
    let writes = Selection([AxisSelection::ALL, AxisSelection::fix(1)]);
    t.write_slice(writes.clone(), &z, Conflict::REJECT)?;
    let mut tr = (&mut t).permute([2, 1], Access::WRITE)?;
    let col = Selection([AxisSelection::fix(1), AxisSelection::ALL]);
    tr.write_slice(col.clone(), &row, Conflict::REJECT)?;
    let mut c: ViewMut<_, _, 1> = (&mut tr).borrow_slice(col, Access::WRITE)?;
    let bad = Tensor::new([two.clone()], Values([a, big]))?;
    let error = (&mut c)
        .result_in(SAME_OBJ)
        .componentwise_addition(&bad, Pairing::ALIGNED)
        .unwrap_err();
    assert_eq!(
        (error.coordinate, error.owner_coordinate),
        (vec![2], vec![2, 1])
    );
    assert_eq!(c.read_component(Flat(1))?, a);
    (&mut c)
        .result_in(SAME_OBJ)
        .componentwise_addition(&row, Pairing::ALIGNED)?
        .componentwise_subtraction(&row, Pairing::ALIGNED)?
        .componentwise_multiplication(&row, Pairing::ALIGNED)?
        .finish();
    let sum: Scalar<_, _> = (&c)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(sum, scalar!(Real, I8, 5)?);
    let sel: Scalar<_, _> = (&c)
        .result_in(NEW_OBJ)
        .extract_slice(Selection([AxisSelection::fix(2)]))?
        .finish();
    assert_eq!(sel, scalar!(Real, I8, 4)?);
    let column: View<_, _, 1> = t.borrow_slice(writes, Access::READ)?;
    let diff = (&column)
        .result_in(NEW_OBJ)
        .componentwise_subtraction(&row, Pairing::ALIGNED)?
        .finish();
    assert_eq!(diff.read_component(Flat(2))?, b);
    let product = (&column)
        .result_in(NEW_OBJ)
        .componentwise_multiplication(&row, Pairing::ALIGNED)?
        .finish();
    assert_eq!(product.read_component(Flat(2))?, scalar!(Real, I8, 8)?);
    let from_view = (&row)
        .result_in(NEW_OBJ)
        .componentwise_addition(&column, Pairing::ALIGNED)?
        .finish();
    assert_eq!(from_view.read_component(Flat(2))?, scalar!(Real, I8, 6)?);
    let item = (&column)
        .result_in(NEW_OBJ)
        .broadcast([three, two], [2])?
        .finish();
    assert_eq!(item.read_component(Canonical([3, 2]))?, sel);
    let dup = Selection([AxisSelection::members([2, 2]), AxisSelection::fix(2)]);
    assert_eq!(
        t.write_slice(dup.clone(), &big, Conflict::SUM)
            .unwrap_err()
            .reason,
        Reason::Overflow
    );
    assert_eq!(t.read_component(Canonical([2, 2]))?, b);
    t.write_slice(dup, &b, Conflict::SUM)?;
    assert_eq!(t.read_component(Canonical([2, 2]))?, sel);
    Ok(())
}
