//! Distinguish per-particle observables from a matrix of pairwise products.
use wishbone::*;

#[test]
fn sharing_selection_and_observables() -> Result<()> {
    let runtime = Runtime::setup(RuntimeConfig::default())?;
    let particles = IndexSet::new(["A", "B"])?;
    let a = particles.index("A")?;
    let b = particles.index("B")?;
    let p = Axis::new(
        2,
        Some((&particles, vec![a.clone(), b.clone()])),
        Some("particle"),
    )?;
    let rev = Axis::new(
        2,
        Some((&particles, vec![b.clone(), a.clone()])),
        Some("particle"),
    )?;
    let xy = Axis::new(2, None, Some("component"))?;
    let times = IndexSet::new([0, 1])?;
    let t = Axis::new(2, Some((&times, times.members().to_vec())), Some("time"))?;
    let z = scalar!(Real, I16, 0)?;
    let one = scalar!(Real, I16, 1)?;
    let two = scalar!(Real, I16, 2)?;
    let three = scalar!(Real, I16, 3)?;
    let four = scalar!(Real, I16, 4)?;
    let five = scalar!(Real, I16, 5)?;
    let minus = scalar!(Real, I16, -1)?;
    let mut v: Family<Vector<Real, I16>, 3> = Family::new(
        [t, p.clone()],
        xy.clone(),
        Values([three, four, z, one, one, z, two, three]),
    )?;
    let w: Family<Vector<Real, I16>> =
        Family::new(rev.clone(), xy.clone(), Values([z, one, three, four]))?;
    let mut shared = (&v)
        .result_in(NEW_OBJ)
        .componentwise_addition(&w, Pairing::ALIGNED)?
        .finish();
    assert_eq!(shared.read(Address::canonical([2, 1, 2]))?, four);
    assert_eq!(shared.read(Address::canonical([2, 2, 2]))?, four);
    (&mut shared)
        .result_in(SAME_OBJ)
        .componentwise_subtraction(&w, Pairing::ALIGNED)?
        .componentwise_multiplication(&w, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        shared.read(Address::canonical([1, 1, 1]))?,
        scalar!(Real, I16, 9)?
    );
    assert_eq!(shared.read(Address::canonical([2, 2, 2]))?, three);
    let mut ambiguous: Family<Vector<Real, I16>, 3> =
        Family::new([p.clone(), p.clone()], xy.clone(), Fill(one))?;
    assert_eq!(
        (&mut ambiguous)
            .result_in(SAME_OBJ)
            .componentwise_addition(&w, Pairing::ALIGNED)
            .unwrap_err()
            .reason,
        Reason::Duplicate
    );
    assert_eq!(ambiguous.read(Address::flat(1))?, one);
    let start = runtime.statistics();
    let mut speeds: Family<Scalar<Real, I16>, 2> = (&v)
        .result_in(NEW_OBJ)
        .inner_product(&w, Pairing::ALIGNED, InnerProduct::EUCLIDEAN)?
        .finish();
    assert_eq!(runtime.statistics().since(&start)?.operations().count(), 1);
    assert_eq!(
        speeds.member([1, 1], Access::READ)?,
        scalar!(Real, I16, 25)?
    );
    assert_eq!(
        speeds.member([times.index(0)?, b.clone()], Access::READ)?,
        one
    );
    assert_eq!(speeds.member([2, 1], Access::READ)?, three);
    (&mut speeds).member([2, 2], Access::WRITE)?.write(five)?;
    let sum: Scalar<_, _> = (&speeds)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1, 2])?
        .finish();
    assert_eq!(sum, scalar!(Real, I16, 34)?);
    let totals: Family<Vector<Real, I16>> = (&v)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(
        totals
            .member(a.clone(), Access::READ)?
            .read(Address::flat(1))?,
        four
    );
    assert!(
        (&v).result_in(NEW_OBJ)
            .reduce::<Family<Vector<Real, I16>>>(Reduction::SUM, [3])
            .is_err()
    );
    let matrices: Family<Matrix<Real, I16>, 3> = Family::new(
        rev,
        [xy.clone(), xy.clone()],
        Values([two, z, z, one, z, minus, one, z]),
    )?;
    let transposed = (&matrices)
        .result_in(NEW_OBJ)
        .transpose(Transpose::PLAIN)?
        .finish();
    assert_eq!(
        transposed
            .member(a.clone(), Access::READ)?
            .read(Address::canonical([1, 2]))?,
        one
    );
    let det: Family<Scalar<Real, I16>, 1> = (&matrices).result_in(NEW_OBJ).determinant()?.finish();
    assert_eq!(det.member(a.clone(), Access::READ)?, one);
    assert_eq!(det.member(b.clone(), Access::READ)?, two);
    let mut gram: Family<Matrix<Real, I16>, 3> = (&matrices)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&transposed, Pairing::ALIGNED)?
        .finish();
    let traces: Family<Scalar<Real, I16>, 1> =
        (&gram).result_in(NEW_OBJ).trace(Pairing::ALIGNED)?.finish();
    assert_eq!(traces.member(a.clone(), Access::READ)?, two);
    assert_eq!(traces.member(b.clone(), Access::READ)?, five);
    let sum: Matrix<Real, I16> = (&gram)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(sum.read(Address::canonical([1, 1]))?, five);
    (&mut gram)
        .result_in(SAME_OBJ)
        .matrix_multiplication(&matrices, Pairing::ALIGNED)?
        .finish();
    let mut member = (&mut gram).member(a.clone(), Access::WRITE)?;
    member.write(Address::flat(1), two)?;
    assert_eq!(gram.read(Address::canonical([2, 1, 1]))?, two);
    let products: Family<Vector<Real, I16>> = (&matrices)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&w, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        products
            .member(a.clone(), Access::READ)?
            .read(Address::flat(1))?,
        scalar!(Real, I16, -4)?
    );
    let outer: Family<Matrix<Real, I16>, 4> = (&v)
        .result_in(NEW_OBJ)
        .outer_product(&w, Conjugation::NEITHER)?
        .finish();
    assert_eq!(
        outer.member([1, 1], Access::READ)?.read(Address::flat(1))?,
        scalar!(Real, I16, 9)?
    );
    let subset = Selection([AxisSelection::fix(1), AxisSelection::ALL]);
    let mut first: Family<Vector<Real, I16>, 2, ViewMut<'_, Real, I16, 2>> =
        (&mut v).select(subset, Access::WRITE)?;
    (&mut first)
        .member(a.clone(), Access::WRITE)?
        .write(Address::flat(1), one)?;
    let slice_sum: Vector<Real, I16> = (&first)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(slice_sum.read(Address::flat(2))?, five);
    let copy = (&first).result_in(NEW_OBJ).copy()?.finish();
    let inc = (&first)
        .result_in(NEW_OBJ)
        .componentwise_addition(&w, Pairing::ALIGNED)?
        .finish();
    assert_eq!(inc.read(Address::canonical([1, 1]))?, four);
    let matrix_view: Family<Matrix<Real, I16>, 3, View<'_, _, _, 3>> =
        matrices.select(Selection([AxisSelection::ALL]), Access::READ)?;
    let changed = (&first)
        .result_in(NEW_OBJ)
        .matrix_vector_product(&matrix_view, Pairing::ALIGNED)?
        .finish();
    assert_eq!(changed.read(Address::flat(1))?, scalar!(Real, I16, -4)?);
    let factor = scalar!(Real, I16, 10_000)?;
    let err = (&mut first)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&factor)
        .unwrap_err();
    assert_eq!(err.owner_coordinate, [1, 1, 2]);
    assert_eq!(first.read(Address::flat(1))?, one);
    (&mut first)
        .result_in(SAME_OBJ)
        .componentwise_addition(&w, Pairing::ALIGNED)?
        .componentwise_subtraction(&w, Pairing::ALIGNED)?
        .matrix_vector_product(&matrix_view, Pairing::ALIGNED)?
        .finish();
    assert_eq!(first.read(Address::flat(1))?, scalar!(Real, I16, -4)?);
    assert_eq!(first.read(Address::flat(2))?, one);
    assert_eq!(copy.read(Address::flat(1))?, one);
    first.assign(
        Selection([AxisSelection::ALL, AxisSelection::ALL]),
        &copy.as_tensor(),
        Conflict::REJECT,
    )?;
    assert_eq!(v.read(Address::canonical([2, 1, 1]))?, one);
    let mut selected = (&matrices).result_in(NEW_OBJ).copy()?.finish();
    let mut m: Family<Matrix<Real, I16>, 3, ViewMut<'_, _, _, 3>> =
        (&mut selected).select(Selection([AxisSelection::members([2, 1])]), Access::WRITE)?;
    (&mut m)
        .result_in(SAME_OBJ)
        .matrix_multiplication(&matrix_view, Pairing::ALIGNED)?
        .finish();
    assert_eq!(selected.read(Address::canonical([1, 1, 1]))?, four);
    assert_eq!(selected.read(Address::canonical([2, 1, 1]))?, minus);
    let x: Vector<_, _, View<'_, _, _, 1>> = v.select(
        Selection([AxisSelection::fix(1), AxisSelection::fix(a)]),
        Access::READ,
    )?;
    assert_eq!(x.read(Address::flat(1))?, one);
    Ok(())
}
