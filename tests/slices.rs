//! Typed slices preserve mathematical axes, ownership, and proven declarations.
use wishbone::{Reason, Result, prelude::*, runtime::*};

#[test]
fn typed_slices() -> Result<()> {
    let rt = Runtime::DEFAULT.log_from(NORMAL).collect(TRACE).start()?;
    let (z, one, two, three) = (
        scalar!(Real, I16, 0)?,
        scalar!(Real, I16, 1)?,
        scalar!(Real, I16, 2)?,
        scalar!(Real, I16, 3)?,
    );
    let axis = Axis::new(3, None, None)?;
    let mut a = Matrix::new(
        axis.clone(),
        axis.clone(),
        Values([one, two, z, two, three, one, z, one, two]),
        Property::SYMMETRIC,
    )?;
    let id = a.describe().tensor.storage.id;
    let row = a.borrow_slice(Row(Position(2)), Access::READ)?;
    let col = a.borrow_slice(Column(Position(2)), Access::READ)?;
    assert_eq!(row.describe().tensor.shape, [1, 3]);
    assert_eq!(col.describe().tensor.shape, [3, 1]);
    assert_eq!(row.describe().tensor.storage.id, id);
    assert_eq!(row.describe().properties, Property::GENERAL);
    assert_eq!(row.read_component(Canonical([1, 3]))?, one);
    let dot = (&row)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&col, Pairing::ALIGNED)?
        .finish();
    assert_eq!(dot.describe().tensor.shape, [1, 1]);
    assert_eq!(dot.read_component(Flat(1))?, scalar!(Real, I16, 14)?);
    let copy = (&a)
        .result_in(NEW_OBJ)
        .extract_slice(Block(2..=3, 2..=3))?
        .finish();
    assert_eq!(
        rt.statistics().events().last().unwrap().operation,
        "extract_slice"
    );
    assert_eq!(copy.describe().properties, Property::SYMMETRIC);
    assert_ne!(copy.describe().tensor.storage.id, id);
    let single = copy.borrow_slice(Block(1..=1, 2..=2), Access::READ)?;
    assert_eq!(single.describe().tensor.shape, [1, 1]);
    assert_eq!(single.describe().properties, Property::GENERAL);
    assert_eq!(
        a.borrow_slice(Block(1..=2, 2..=3), Access::READ)?
            .describe()
            .properties,
        Property::GENERAL
    );
    let err = a
        .write_slice(Row(Position(1)), &copy, Conflict::REJECT)
        .unwrap_err();
    assert_eq!(err.operation, "write_slice");
    assert_eq!(a.describe().properties, Property::SYMMETRIC);
    assert_eq!(a.read_component(Flat(1))?, one);
    let err = (&a)
        .result_in(NEW_OBJ)
        .extract_slice(Block(1..=4, 1..=2))
        .unwrap_err();
    assert_eq!(
        (err.operation, err.reason),
        ("extract_slice", Reason::OutOfRange)
    );
    assert_eq!(
        a.borrow_slice(Row(Position(0)), Access::READ)
            .unwrap_err()
            .operation,
        "borrow_slice"
    );
    let reduced = Selection([AxisSelection::fix(1), AxisSelection::ALL]);
    assert!(a.borrow_slice(reduced.clone(), Access::READ).is_err());
    let tensor = a.as_tensor();
    let rank_one: View<_, _, 1> = tensor.borrow_slice(reduced, Access::READ)?;
    assert_eq!(rank_one.describe().shape, [3]);
    let rank_two: Tensor<_, _, 2> = (&tensor)
        .result_in(NEW_OBJ)
        .extract_slice(Column(Position(2)))?
        .finish();
    assert_eq!(rank_two.describe().shape, [3, 1]);

    // A failed nested edit keeps both declarations. A later successful
    // update must reach the root through a general intermediate row.
    let mut block = (&mut a).borrow_slice(Block(2..=3, 2..=3), Access::WRITE)?;
    let mut last = (&mut block).borrow_slice(Row(Position(2)), Access::WRITE)?;
    assert!(last.write_component(Flat(3), z).is_err());
    assert_eq!(block.describe().properties, Property::SYMMETRIC);
    let mut last = (&mut block).borrow_slice(Row(Position(2)), Access::WRITE)?;
    (&mut last)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&two)?
        .finish();
    assert_eq!(block.describe().properties, Property::GENERAL);
    assert_eq!(a.describe().properties, Property::GENERAL);
    assert_eq!(a.read_component(Canonical([3, 2]))?, two);
    assert_eq!(copy.read_component(Canonical([2, 1]))?, one);
    a.write_slice(Block(2..=3, 2..=3), &copy, Conflict::REJECT)?;
    assert_eq!(a.describe().properties, Property::GENERAL);
    a.declare_properties(Property::SYMMETRIC)?;
    let replacement = (&a)
        .result_in(NEW_OBJ)
        .extract_slice(Row(Position(2)))?
        .finish();
    a.write_slice(Row(Position(1)), &replacement, Conflict::REJECT)?;
    assert_eq!(a.read_component(Flat(1))?, two);
    assert_eq!(a.describe().tensor.storage.id, id);
    assert_eq!(a.describe().properties, Property::GENERAL);

    let mut v = Vector::new(axis.clone(), Values([one, two, three]))?;
    let part = (&v).result_in(NEW_OBJ).extract_slice(2..=2)?.finish();
    assert_eq!(part.describe().shape, [1]);
    assert_eq!(part.read_component(Flat(1))?, two);
    v.write_slice(1..=1, &part, Conflict::REJECT)?;
    let mut window = (&mut v).borrow_slice(2..=3, Access::WRITE)?;
    window.write_component(Flat(1), z)?;
    assert_eq!(v.read_component(Flat(1))?, two);
    assert_eq!(v.read_component(Flat(2))?, z);
    assert_eq!(part.read_component(Flat(1))?, two);

    let mut family: Family<Vector<Real, I16>> = Family::new(axis.clone(), axis.clone(), Fill(z))?;
    let subset = Selection([AxisSelection::members([1]), AxisSelection::range(2, 3, 1)]);
    let mut f = (&mut family).borrow_slice(subset.clone(), Access::WRITE)?;
    let mut member = (&mut f).borrow_member(Canonical([1]), Access::WRITE)?;
    member.write_component(Flat(1), two)?;
    assert_eq!(family.read_component(Canonical([1, 2]))?, two);
    let owned = (&family)
        .result_in(NEW_OBJ)
        .extract_slice(subset.clone())?
        .finish();
    assert_eq!(owned.describe().shape, [1, 2]);
    family.write_slice(subset.clone(), &z, Conflict::REJECT)?;
    family.write_slice(subset, &owned, Conflict::REJECT)?;
    assert_eq!(family.read_component(Canonical([1, 2]))?, two);

    let diagonal = Matrix::new(
        axis.clone(),
        axis,
        Fill(z),
        [
            Property::DIAGONAL,
            Property::UPPER_TRIANGULAR,
            Property::SYMMETRIC,
        ],
    )?;
    let reverse = AxisSelection::range(3, 1, -1);
    let principal = diagonal.borrow_slice(Selection([reverse.clone(), reverse]), Access::READ)?;
    assert_eq!(
        principal.describe().properties,
        Property::from([Property::DIAGONAL, Property::SYMMETRIC])
    );
    let different = diagonal.borrow_slice(
        Selection([
            AxisSelection::members([1, 3]),
            AxisSelection::members([3, 1]),
        ]),
        Access::READ,
    )?;
    assert_eq!(different.describe().properties, Property::GENERAL);
    labelled_submatrices()?;
    nested_edits()
}

// A slice of a slice must use the immediate parent's row and column order.
fn nested_edits() -> Result<()> {
    let z = scalar!(Real, I16, 0)?;
    let one = scalar!(Real, I16, 1)?;
    let axis = Axis::new(4, None, None)?;
    let props = Property::from([Property::DIAGONAL, Property::SYMMETRIC]);
    let mut a = Matrix::new(axis.clone(), axis, Fill(z), props)?;
    let mut corner = (&mut a).borrow_slice(Block(2..=4, 2..=4), Access::WRITE)?;
    let mut column = (&mut corner).borrow_slice(Column(Position(2)), Access::WRITE)?;
    column.write_component(Canonical([2, 1]), one)?;
    assert_eq!(corner.describe().properties, props);
    assert_eq!(a.describe().properties, props);
    assert_eq!(a.read_component(Canonical([3, 3]))?, one);

    // Check declarations after the full symmetric write, never while only
    // one half of a symmetric pair has been committed.
    let mut corner = (&mut a).borrow_slice(Block(2..=4, 2..=4), Access::WRITE)?;
    corner.write_slice(Block(1..=2, 1..=2), &one, Conflict::REJECT)?;
    assert_eq!(corner.describe().properties, Property::SYMMETRIC);
    assert_eq!(a.describe().properties, Property::SYMMETRIC);
    let mut row = (&mut a).borrow_slice(Row(Position(3)), Access::WRITE)?;
    let mut cell = (&mut row).borrow_slice(Column(Position(2)), Access::WRITE)?;
    cell.write_component(Flat(1), z)?;
    assert_eq!(a.describe().properties, Property::GENERAL);
    assert_eq!(a.read_component(Canonical([2, 3]))?, one);
    assert_eq!(a.read_component(Canonical([3, 2]))?, z);
    Ok(())
}

fn labelled_submatrices() -> Result<()> {
    let set = IndexSet::new(["a", "b", "c"])?;
    let (a, b, c) = (set.index("a")?, set.index("b")?, set.index("c")?);
    let rows = Axis::new(3, Some((&set, set.members().to_vec())), Some("rows"))?;
    let cols = Axis::new(
        3,
        Some((&set, vec![c.clone(), a.clone(), b.clone()])),
        Some("columns"),
    )?;
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let props = Property::from([
        Property::HERMITIAN,
        Property::DIAGONAL,
        Property::UPPER_TRIANGULAR,
    ]);
    let mut m = Matrix::new(rows, cols, Fill(z), props)?;
    let row = m.borrow_slice(Row(Identity(&a)), Access::READ)?;
    assert_eq!(row.describe().tensor.shape, [1, 3]);
    assert_eq!(row.read_component(ByIndex([&a, &c]))?, z);
    assert_eq!(
        m.borrow_slice(Column(Identity(&c)), Access::READ)?
            .describe()
            .tensor
            .shape,
        [3, 1]
    );
    let unrelated = IndexSet::new(["a"])?.index("a")?;
    assert!(
        m.borrow_slice(Row(Identity(&unrelated)), Access::READ)
            .is_err()
    );
    assert_eq!(
        m.borrow_slice(Block(1..=2, 1..=2), Access::READ)?
            .describe()
            .properties,
        Property::GENERAL
    );
    let before = (&m)
        .result_in(NEW_OBJ)
        .extract_slice(Block(1..=2, 2..=3))?
        .finish();
    assert_eq!(before.describe().properties, props);
    let mut principal = (&mut m).borrow_slice(Block(1..=2, 2..=3), Access::WRITE)?;
    let mut off = (&mut principal).borrow_slice(Block(1..=1, 2..=2), Access::WRITE)?;
    off.write_component(Flat(1), i)?;
    assert_eq!(principal.describe().properties, Property::UPPER_TRIANGULAR);
    assert_eq!(m.describe().properties, Property::UPPER_TRIANGULAR);
    assert_eq!(m.read_component(ByIndex([&a, &b]))?, i);
    assert_eq!(m.read_component(ByIndex([&b, &a]))?, z);
    assert_eq!(before.read_component(ByIndex([&a, &b]))?, z);
    Ok(())
}
