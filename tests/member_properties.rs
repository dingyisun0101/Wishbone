//! Member declarations follow identity through regrouping and projection.
use wishbone::{Result, prelude::*, serialization::*, types::Change};
#[test]
fn distinct_members() -> Result<()> {
    Runtime::DEFAULT.start()?;
    type M = Matrix<Real, F64>;
    type Group = Family<M, 3>;
    use Property as P;
    let index = IndexSet::new(["a", "b", "c"])?;
    let labels = index.members();
    let members = Axis::new(2, Some((&index, labels[..2].to_vec())), None)?;
    let a = Axis::new(2, None, None)?;
    let z = scalar!(Real, F64, 0.0)?;
    let o = scalar!(Real, F64, 1.0)?;
    let left = M::new(
        a.clone(),
        a.clone(),
        Values([z, o, o, z]),
        [P::SYMMETRIC, P::ZERO_DIAGONAL],
    )?;
    let right = M::new(
        a.clone(),
        a.clone(),
        Values([z, o, z, z]),
        P::UPPER_TRIANGULAR,
    )?;
    let mut f: Group = Family::from_members(members, &[left, right])?;
    let get = |x: &Group, i| -> Result<P> {
        Ok(x.borrow_member(Canonical([i]), Access::READ)?
            .describe()
            .properties)
    };
    let both = P::from([P::SYMMETRIC, P::ZERO_DIAGONAL]);
    assert_eq!(get(&f, 1)?, both);
    assert_eq!(get(&f, 2)?, P::UPPER_TRIANGULAR);
    let independent = (&f).result_in(NEW_OBJ).copy()?.finish();
    assert_eq!(get(&independent, 1)?, both);
    let archive = Dataset::new([("g", &f)], Metadata::new())?.serialize(Purpose::ARCHIVE)?;
    let copy: Group = Snapshot::from_parts(archive.parts())?
        .deserialize(Roots::ALL, Restore::WORKING)?
        .take("g")?;
    assert_eq!(get(&copy, 1)?, both);
    assert_eq!(get(&copy, 2)?, P::UPPER_TRIANGULAR);
    {
        let mut subset: Family<M, 3, ViewMut<'_, Real, F64, 3>> =
            (&mut f).borrow_members(Selection([AxisSelection::members([2, 1])]), Access::WRITE)?;
        let mut x = (&mut subset).borrow_member(Canonical([2]), Access::WRITE)?;
        assert!(x.declare_properties(P::DIAGONAL).is_err());
        assert_eq!(x.describe().properties, both);
        let mut block = (&mut x).borrow_slice(
            Selection([AxisSelection::ALL, AxisSelection::ALL]),
            Access::WRITE,
        )?;
        block.write_component(Flat(2), z)?;
    }
    assert_eq!(get(&f, 1)?, P::ZERO_DIAGONAL);
    f.write_component(Flat(2), o)?;
    assert_eq!(get(&f, 1)?, P::ZERO_DIAGONAL);
    (&mut f)
        .borrow_member(Canonical([1]), Access::WRITE)?
        .declare_properties(both)?;
    assert_eq!(get(&f, 1)?, both);
    let mut block = (&mut f).borrow_slice(
        Selection([
            AxisSelection::ALL,
            AxisSelection::members([1]),
            AxisSelection::members([2]),
        ]),
        Access::WRITE,
    )?;
    block.write_component(Flat(1), z)?;
    assert_eq!(get(&f, 1)?, P::ZERO_DIAGONAL);
    assert_eq!(get(&f, 2)?, P::UPPER_TRIANGULAR);
    let new = (&f).result_in(NEW_OBJ).convert(F32)?.finish();
    assert_eq!(
        new.borrow_member(Canonical([2]), Access::READ)?
            .describe()
            .properties,
        P::UPPER_TRIANGULAR
    );
    Family::edit_membership(Change::new(
        &mut f,
        1,
        vec![(labels[2].clone(), vec![z; 4])],
        vec![labels[0].clone()],
    ))?;
    assert_eq!(get(&f, 1)?, P::UPPER_TRIANGULAR);
    assert_eq!(get(&f, 2)?, P::GENERAL);
    assert_eq!(get(&copy, 1)?, both);
    let scalars: Family<Scalar<Real, F64>, 2> =
        Family::from_members([a.clone(), a], &[z, o, z, o])?;
    assert_eq!(scalars.read_component(Flat(4))?, o);
    Ok(())
}
