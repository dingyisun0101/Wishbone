//! Validate even unreachable kernel rows. A draw publishes both endpoints or neither.
use wishbone::{Result, discrete::Boundary, prelude::*, random::*};
#[test]
fn probability_kernels() -> Result<()> {
    Runtime::DEFAULT.start()?;
    product_steps_follow_component_boundaries_and_global_addresses()?;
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
    let grid = Axis::new(2, None, None)?;
    let flat = Vector::new(Axis::new(4, None, None)?, Values([a, z, z, z]))?;
    let weight = scalar!(Real, U64, 1)?;
    let product = [(&grid, Boundary::PERIODIC); 2];
    let fixed = StepLaw::Fixed([scalar!(Real, I128, -1)?, scalar!(Real, I128, 3)?]);
    let seq = Random(&stream, Draw::at(0), Joint(&flat, fixed)).lattice_pairs(product)?;
    let event = seq.pair_at(95)?;
    assert_eq!(event.source.0, [1, 1]);
    assert_eq!(
        event.raw,
        [scalar!(Real, I128, 0)?, scalar!(Real, I128, 4)?]
    );
    assert_eq!(event.target.0, [2, 2]);
    let mixture = StepLaw::Mixture(vec![
        (
            weight,
            StepLaw::UniformRadius(z, a, Quantization::Nearest, Origin::Include),
        ),
        (
            weight,
            StepLaw::PowerRadius(
                a,
                scalar!(Real, F64, 9.)?,
                half,
                Quantization::Truncate,
                Origin::Exclude,
            ),
        ),
    ]);
    let seq = Random(&stream, Draw::at(2), Joint(&flat, mixture)).lattice_pairs(product)?;
    let mut items = vec![];
    seq.fill_pairs(5, 5000, &mut items)?;
    for (i, event) in items.iter().enumerate() {
        let reference = seq.pair_at(i + 5)?;
        assert_eq!(event.displacement, reference.displacement);
        assert!(event.target.0.iter().all(|x| (1..=2).contains(x)));
    }
    let empty = StepLaw::UniformRadius(z, half, Quantization::Truncate, Origin::Exclude);
    assert!(
        Random(&stream, Draw::at(0), Joint(&flat, empty))
            .lattice_pairs(product)
            .is_err()
    );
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
    let seq = Random(&stream, Draw::at(0), Joint(&p, &m)).indexed_pairs()?;
    let mut filled = vec![];
    seq.fill_pairs(1, 32769, &mut filled)?;
    assert_eq!(seq.pairs(1, 32769)?.collect::<Result<Vec<_>>>()?, filled);
    assert!(seq.fill_pairs(usize::MAX, 2, &mut filled).is_err());
    assert!(seq.pair_at(0).is_err());
    let mut hits = 0;
    for k in 1..=32769 {
        let s = usize::from(x.borrow_member(Flat(k), Access::READ)? == &left.members()[1]);
        hits += s;
        assert_eq!(filled[k - 1], (s + 1, 2 - s));
        if k % 127 == 0 {
            assert_eq!(seq.pair_at(k)?, filled[k - 1]);
        }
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

fn product_steps_follow_component_boundaries_and_global_addresses() -> Result<()> {
    let z = scalar!(Real, F64, 0.)?;
    let one = scalar!(Real, F64, 1.)?;
    let grid = Axis::new(6, None, None)?;
    let rows = Axis::new(2, None, None)?;
    let cols = Axis::new(3, None, None)?;
    let p = Vector::new(grid, Values([z, z, one, z, z, z]))?;
    let labels = IndexSet::new(["skip", "take"])?;
    let support = Axis::new(2, Some((&labels, labels.members().to_vec())), None)?;
    let permuted = Axis::new(
        2,
        Some((&labels, labels.members().iter().rev().cloned().collect())),
        None,
    )?;
    let w = Vector::new(support, Values([z, one]))?;
    let offsets: Family<Vector<Real, I32>> = Family::new(
        permuted,
        rows.clone(),
        Values([
            scalar!(Real, I32, -1)?,
            scalar!(Real, I32, 2)?,
            scalar!(Real, I32, 0)?,
            scalar!(Real, I32, 0)?,
        ]),
    )?;
    let mut stream = RandomStream::new(Seed::fixed(355))?;
    let n = Axis::new(17, None, None)?;
    for (boundary, expected) in [
        (Boundary::CLAMP, 6),
        (Boundary::PERIODIC, 5),
        (Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS, 4),
        (Boundary::REFLECT_WITH_REPEATED_ENDPOINTS, 5),
    ] {
        let law = || {
            Joint(
                &p,
                Increments(
                    &offsets,
                    &w,
                    [(&rows, Boundary::PERIODIC), (&cols, boundary)],
                ),
            )
        };
        let (a, b) =
            Random(&stream, Draw::at(4), law()).sample_pair([n.clone()], Outcome::POSITION)?;
        let (x, y) = Random(&stream, Draw::at(4).origin(Canonical([13])), law())
            .sample_pair([Axis::new(1, None, None)?], Outcome::POSITION)?;
        assert_eq!(x.read_component(Flat(1))?, scalar!(Real, Usize, 3)?);
        assert_eq!(
            y.read_component(Flat(1))?,
            Scalar::<Real, Usize>::__literal([expected])?
        );
        for k in 1..=17 {
            assert_eq!(a.read_component(Flat(k))?, x.read_component(Flat(1))?);
            assert_eq!(b.read_component(Flat(k))?, y.read_component(Flat(1))?);
        }
    }
    for bad in [
        [(&rows, Boundary::PERIODIC), (&rows, Boundary::CLAMP)],
        [(&rows, Boundary::PRESERVE), (&cols, Boundary::CLAMP)],
    ] {
        assert!(
            Random(
                &mut stream,
                Draw::NEXT,
                Joint(&p, Increments(&offsets, &w, bad))
            )
            .sample_pair([n.clone()], Outcome::POSITION)
            .is_err()
        );
    }
    assert_eq!(stream.describe().cursor, Some(0));
    Ok(())
}
