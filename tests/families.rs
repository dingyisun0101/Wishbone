//! Shared axes, independent values and all-or-nothing membership changes.
use wishbone::{Category, Result, prelude::*, runtime::*, types::Change};
#[test]
fn grouped_edits_and_shared_matrices() -> Result<()> {
    let runtime = Runtime::setup(RuntimeConfig::default().log_from(NORMAL))?;
    let particles = IndexSet::new(["A", "B", "C"])?;
    let a = particles.index("A")?;
    let b = particles.index("B")?;
    let c = particles.index("C")?;
    let ab = Axis::new(2, Some((&particles, vec![a.clone(), b.clone()])), None)?;
    let ba = Axis::new(2, Some((&particles, vec![b.clone(), a.clone()])), None)?;
    let xyz = IndexSet::new(["x", "y", "z"])?;
    let components = Axis::new(3, Some((&xyz, xyz.members().to_vec())), None)?;
    let zyx = Axis::new(
        3,
        Some((&xyz, xyz.members().iter().rev().cloned().collect())),
        None,
    )?;
    let (z, o, t, three, four, five, six, m, neg) = (
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
        scalar!(Real, F64, 3.0)?,
        scalar!(Real, F64, 4.0)?,
        scalar!(Real, F64, 5.0)?,
        scalar!(Real, F64, 6.0)?,
        scalar!(Real, F64, -1.0)?,
        scalar!(Real, F64, -2.0)?,
    );
    let mut sources = [
        Vector::new(components.clone(), Values([z, neg, four]))?,
        Vector::new(zyx, Values([neg, z, t]))?,
    ];
    let mut velocities = Family::from_members(ba.clone(), &sources)?;
    sources[0].write_component(Flat(1), t)?;
    assert_eq!(
        velocities
            .borrow_member(ByIndex([&b]), Access::READ)?
            .read_component(Flat(1))?,
        z
    );
    let mut positions: Family<Vector<Real, F64>> = Family::new(
        ab.clone(),
        components.clone(),
        Values([o, t, three, four, five, six]),
    )?;
    let dr = (&velocities)
        .result_in(NEW_OBJ)
        .scalar_multiplication(&scalar!(Real, F64, 0.5)?)?
        .finish();
    (&mut positions)
        .result_in(SAME_OBJ)
        .componentwise_addition(&dr, Pairing::ALIGNED)?
        .finish();
    let sum: Vector<Real, F64> = (&positions)
        .result_in(NEW_OBJ)
        .reduce(Reduction::SUM, [1])?
        .finish();
    assert_eq!(
        sum.into_tensor()
            .into_storage()
            .0
            .iter()
            .collect::<Vec<_>>(),
        [six, six, scalar!(Real, F64, 10.0)?]
    );
    assert_eq!(
        positions
            .borrow_member(ByIndex([&a]), Access::READ)?
            .read_component(Flat(1))?,
        t
    );
    let mut masses: Family<Scalar<Real, F64>, 1> = Family::new(ab.clone(), [], Fill(o))?;
    let bad = Change::new(
        &mut positions,
        1,
        vec![(c.clone(), vec![o, t, three])],
        vec![],
    )
    .and(Change::new(
        &mut velocities,
        1,
        vec![(c.clone(), vec![z, t])],
        vec![],
    ))
    .and(Change::new(
        &mut masses,
        1,
        vec![(c.clone(), vec![four])],
        vec![],
    ));
    assert_eq!(
        Family::edit_membership(bad).unwrap_err().category,
        Category::Shape
    );
    assert_eq!(positions.describe().shape, [2, 3]);
    assert_eq!(masses.describe().shape, [2]);
    let good = Change::new(
        &mut positions,
        1,
        vec![(c.clone(), vec![o, t, three])],
        vec![],
    )
    .and(Change::new(
        &mut velocities,
        1,
        vec![(c.clone(), vec![z, t, neg])],
        vec![],
    ))
    .and(Change::new(
        &mut masses,
        1,
        vec![(c.clone(), vec![four])],
        vec![],
    ));
    Family::edit_membership(good)?;
    assert_eq!(positions.describe().shape, [3, 3]);
    assert_eq!(masses.read_component(ByIndex([&c]))?, four);
    Family::edit_membership(Change::new(&mut velocities, 1, vec![], vec![c]))?;
    assert!(
        (&mut positions)
            .result_in(SAME_OBJ)
            .componentwise_addition(&velocities, Pairing::ALIGNED)
            .is_err()
    );
    let times = IndexSet::new([0, 1])?;
    let time = Axis::new(2, Some((&times, times.members().to_vec())), None)?;
    let mut both: Family<Vector<Real, F64>, 3> = Family::new(
        [time, ba],
        components.clone(),
        Values([z, neg, four, t, z, neg, o, t, three, four, five, six]),
    )?;
    let rotations: Family<Matrix<Real, F64>, 3> = Family::new(
        ab,
        [components.clone(), components],
        Values([z, m, z, o, z, z, z, z, o, z, o, z, m, z, z, z, z, o]),
    )?;
    let before = runtime.statistics();
    (&mut both)
        .result_in(SAME_OBJ)
        .matrix_vector_product(&rotations, Pairing::ALIGNED)?
        .finish();
    assert_eq!(
        runtime
            .statistics()
            .since(&before)?
            .operations()
            .map(|(_, _, _, r)| r.calls)
            .sum::<u64>(),
        1
    );
    assert_eq!(
        both.into_tensor()
            .into_storage()
            .0
            .iter()
            .collect::<Vec<_>>(),
        [
            neg,
            z,
            four,
            z,
            t,
            neg,
            t,
            m,
            three,
            scalar!(Real, F64, -5.0)?,
            four,
            six
        ]
    );
    Ok(())
}
