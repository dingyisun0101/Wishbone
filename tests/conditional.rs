//! Validate even unreachable kernel rows. A draw publishes both endpoints or neither.
use wishbone::{Result, discrete::Boundary, prelude::*, random::*};
#[test]
fn probability_kernels() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let z = scalar!(Real, F64, 0.)?;
    let a = scalar!(Real, F64, 1.)?;
    let half = scalar!(Real, F64, 0.5)?;
    let left = IndexSet::new(["a", "b"])?;
    let right = IndexSet::new(["x", "y"])?;
    let axis = |set: &IndexSet| Axis::new(2, Some((set, set.members().to_vec())), None);
    let rows = axis(&left)?;
    let cols = axis(&right)?;
    let reverse = Axis::new(
        2,
        Some((&left, left.members().iter().rev().cloned().collect())),
        None,
    )?;
    let p = Vector::new(rows.clone(), Values([half, half]))?;
    let only = Vector::new(rows.clone(), Values([a, z]))?;
    let m = Matrix::new(
        reverse,
        cols.clone(),
        Values([a, z, z, a]),
        Property::GENERAL,
    )?;
    let bad = Matrix::new(
        rows.clone(),
        cols.clone(),
        Values([a, z, half, z]),
        Property::GENERAL,
    )?;
    let mut stream = RandomStream::new(Seed::fixed(1729))?;
    let batch = [Axis::new(32769, None, None)?];
    assert!(
        Random(&mut stream, Draw::NEXT, Joint(&only, &bad))
            .sample_pair(batch.clone(), Outcome::IDENTITY)
            .is_err()
    );
    assert_eq!(stream.describe().cursor, Some(0));
    let (x, y) = Random(&mut stream, Draw::NEXT, Joint(&p, &m))
        .sample_pair(batch.clone(), Outcome::IDENTITY)?;
    assert_eq!(stream.describe().cursor, Some(1));
    let r1 = Vector::new(cols.clone(), Values([z, a]))?;
    let r2 = Vector::new(cols.clone(), Values([a, z]))?;
    let rowspec = [&r1, &r2];
    let (first, second) = Random(
        &stream,
        Draw::at(0),
        Joint(&p, ConditionalRows(&rows, &rowspec)),
    )
    .sample_pair(batch.clone(), Outcome::POSITION)?;
    let steps = Vector::new(
        rows.clone(),
        Values([scalar!(Real, I32, 1)?, scalar!(Real, I32, -1)?]),
    )?;
    let (i, j) = Random(
        &stream,
        Draw::at(0),
        Joint(&p, Increments(&steps, &p, Boundary::PERIODIC)),
    )
    .sample_pair(batch.clone(), Outcome::IDENTITY)?;
    let mut hits = 0;
    for k in 1..=32769 {
        let s = usize::from(x.borrow_member(Flat(k), Access::READ)? == &left.members()[1]);
        hits += s;
        assert_eq!(
            y.borrow_member(Flat(k), Access::READ)?,
            &right.members()[1 - s]
        );
        assert_eq!(i.borrow_member(Flat(k), Access::READ)?, &left.members()[s]);
        assert_eq!(
            j.borrow_member(Flat(k), Access::READ)?,
            &left.members()[1 - s]
        );
        let one = scalar!(Real, Usize, 1)?;
        let two = scalar!(Real, Usize, 2)?;
        assert_eq!(first.read_component(Flat(k))?, [one, two][s]);
        assert_eq!(second.read_component(Flat(k))?, [two, one][s]);
    }
    assert!((15000..17800).contains(&hits));
    for k in [1, 7, 1009, 32769] {
        let (u, v) = Random(&stream, Draw::at(0).origin(Canonical([k])), Joint(&p, &m))
            .sample_pair([Axis::new(1, None, None)?], Outcome::IDENTITY)?;
        assert_eq!(
            u.borrow_member(Flat(1), Access::READ)?,
            x.borrow_member(Flat(k), Access::READ)?
        );
        assert_eq!(
            v.borrow_member(Flat(1), Access::READ)?,
            y.borrow_member(Flat(k), Access::READ)?
        );
    }
    let intervals = Axis::new(2, None, Some("component"))?;
    let low = Vector::new(intervals.clone(), Values([z, half]))?;
    let high = Vector::new(intervals.clone(), Values([half, a]))?;
    let v = Vector::<Real, F64>::new(
        intervals.clone(),
        Random(
            &stream.branch("bounded")?,
            Draw::at(1),
            Uniform(
                Included(Along("component", &low)),
                Excluded(Along("component", &high)),
            ),
        ),
    )?;
    assert_ne!(v.read_component(Flat(1))?, v.read_component(Flat(2))?);
    let v = Vector::new(
        intervals,
        Random(
            &stream.branch("distinct")?,
            Draw::at(1),
            WithoutReplacement(&high, Weighting::EQUAL),
        ),
    )?;
    assert_ne!(v.read_component(Flat(1))?, v.read_component(Flat(2))?);
    Ok(())
}
