//! Exhaustive comparison against direct recounts.
use wishbone::{Result, prelude::*, serialization::*, statistics::*};
fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}
fn categories(k: usize) -> Result<(Vec<Index>, Axis)> {
    let set = IndexSet::new(0..k as i64)?;
    let labels = set.members().to_vec();
    let axis = Axis::new(k, Some((&set, labels.clone())), None)?;
    Ok((labels, axis))
}
fn number(n: usize) -> Result<Scalar<Real, U8>> {
    Scalar::__literal([n.try_into().unwrap()])
}
fn digits(mut code: usize, n: usize, k: usize) -> Vec<usize> {
    (0..n)
        .map(|_| {
            let x = code % k;
            code /= k;
            x
        })
        .collect()
}
#[test]
fn exhaustive() -> Result<()> {
    std::sync::Once::call_once(&START, || {
        Runtime::DEFAULT.start().unwrap();
    });
    let (mut total, mut edits, mut equal) = (0, 0, 0);
    for k in 1usize..=4 {
        let (names, c) = categories(k)?;
        for n in 0..=5 {
            for code in 0..k.pow(n) {
                total += 1;
                let mut x = digits(code, n as usize, k);
                let family: Family<Index, 1> = Family::new(
                    axis(x.len())?,
                    [],
                    Assignments(&c, Values(x.iter().map(|&p| names[p].clone()))),
                )?;
                let mut h = CountedAssignment::new(family, U8, [1])?;
                for i in 0..x.len() {
                    let old = x[i];
                    for (p, name) in names.iter().enumerate() {
                        edits += 1;
                        let change = h.replace_member(Flat(i + 1), name)?;
                        equal += usize::from(change.is_none());
                        assert_eq!(change.is_none(), old == p);
                        assert_eq!(
                            h.assignments().borrow_member(Flat(i + 1), Access::READ)?,
                            name
                        );
                        x[i] = p;
                        for j in 0..k {
                            assert_eq!(
                                h.borrow_histogram().read_component(Canonical([j + 1]))?,
                                number(x.iter().filter(|&&v| v == j).count())?
                            )
                        }
                        x[i] = old;
                        h.replace_member(Flat(i + 1), &names[old])?;
                    }
                }
            }
        }
    }
    assert_eq!((total, edits, equal), (1798, 30942, 8286));
    let (names, c) = categories(3)?;
    let mut edits = 0;
    for over in [vec![1], vec![2], vec![1, 2]] {
        for code in 0..729 {
            let mut x = digits(code, 6, 3);
            let family: Family<Index, 2> = Family::new(
                [axis(2)?, axis(3)?],
                [],
                Assignments(&c, Values(x.iter().map(|&p| names[p].clone()))),
            )?;
            let mut h = CountedAssignment::new(family, U8, over.iter())?;
            for i in 0..6 {
                let old = x[i];
                for (p, name) in names.iter().enumerate() {
                    edits += 1;
                    h.replace_member(Flat(i + 1), name)?;
                    x[i] = p;
                    let r = h.borrow_histogram();
                    let groups = match over.as_slice() {
                        [1] => 3,
                        [2] => 2,
                        _ => 1,
                    };
                    for g in 0..groups {
                        for j in 0..3 {
                            let expected = (0..6)
                                .filter(|&q| {
                                    x[q] == j
                                        && match groups {
                                            3 => q % 3 == g,
                                            2 => q / 3 == g,
                                            _ => true,
                                        }
                                })
                                .count();
                            let actual = if groups == 1 {
                                r.read_component(Canonical([j + 1]))?
                            } else {
                                r.read_component(Canonical([g + 1, j + 1]))?
                            };
                            assert_eq!(actual, number(expected)?);
                        }
                    }
                    x[i] = old;
                    h.replace_member(Flat(i + 1), &names[old])?;
                }
            }
        }
    }
    assert_eq!(edits, 39366);
    Ok(())
}
#[test]
fn capacity_and_recovery() -> Result<()> {
    std::sync::Once::call_once(&START, || {
        Runtime::DEFAULT.start().unwrap();
    });
    let (names, c) = categories(2)?;
    let make = |r, s| -> Result<Family<Index, 2>> {
        Family::new(
            [axis(r)?, axis(s)?],
            [],
            Assignments(&c, Values(vec![names[0].clone(); r * s])),
        )
    };
    let x = CountedAssignment::new(make(2, 128)?, U8, [1, 2])
        .unwrap_err()
        .input;
    let mut h = CountedAssignment::new(x, U8, [2])?;
    assert!(h.replace_member(Flat(0), &names[1]).is_err());
    assert!(h.replace_member(Flat(1), &categories(2)?.0[1]).is_err());
    assert_eq!(
        h.borrow_histogram().read_component(Canonical([1, 1]))?,
        number(128)?
    );
    assert!(CountedAssignment::new(make(1, 1)?, U8, [1, 1]).is_err());
    assert!(CountedAssignment::new(make(1, 1)?, U8, [3]).is_err());
    assert!(CountedAssignment::new(make(1, 1)?, I8, [1]).is_err());
    for (r, s) in [(2, 0), (0, 2), (2, 3)] {
        let x = make(r, s)?;
        let h = CountedAssignment::new(make(r, s)?, U8, [2])?;
        let t = CountedAssignment::new(make(r, s)?, U16, [1, 2])?;
        let snap = Dataset::new(
            [("labels", &x as &dyn Capture), ("h", &h), ("t", &t)],
            Metadata::new(),
        )?
        .serialize(Purpose::CHECKPOINT)?;
        let mut state =
            Snapshot::from_parts(snap.parts())?.deserialize(Roots::ALL, Restore::WORKING)?;
        let y: Family<Index, 2> = state.take("labels")?;
        let h: CountedAssignment<U8, 2> = state.take("h")?;
        let t: CountedAssignment<U16, 2> = state.take("t")?;
        assert_eq!(h.borrow_histogram().axes().0[0].describe().0, r);
        assert_eq!(h.assignments().assignment_axes(), y.assignment_axes());
        for row in 1..=r {
            assert_eq!(
                h.borrow_histogram().read_component(Canonical([row, 1]))?,
                number(s)?
            )
        }
        assert_eq!(
            t.borrow_histogram().read_component(Canonical([1]))?,
            Scalar::__literal([(r * s).try_into().unwrap()])?
        );
    }
    Ok(())
}

static START: std::sync::Once = std::sync::Once::new();

#[test]
fn growth_and_conversion() -> Result<()> {
    START.call_once(|| {
        Runtime::DEFAULT.start().unwrap();
    });
    let (names, c) = categories(2)?;
    let set = IndexSet::new(1..=256)?;
    let ids = set.members();
    let a = Axis::new(255, Some((&set, ids[..255].to_vec())), Some("site"))?;
    let x: Family<Index, 1> = Family::new(
        a,
        [],
        Assignments(&c, Values((0..255).map(|i| names[i % 2].clone()))),
    )?;
    let mut h = CountedAssignment::new(x, U8, ["site"])?;
    let insert = || vec![(ids[255].clone(), vec![names[1].clone()])];
    assert!(
        Family::edit_membership(wishbone::types::Change::counted(
            &mut h,
            1,
            insert(),
            vec![]
        ))
        .is_err()
    );
    assert_eq!(
        h.borrow_histogram().read_component(Canonical([2]))?,
        number(127)?
    );
    let mut h = h.result_in(SAME_OBJ).convert(U16)?.finish();
    Family::edit_membership(wishbone::types::Change::counted(
        &mut h,
        1,
        insert(),
        vec![],
    ))?;
    assert!((&h).result_in(NEW_OBJ).convert(U8).is_err());
    assert_eq!(
        h.borrow_histogram().read_component(Canonical([2]))?,
        scalar!(Real, U16, 128)?
    );
    Family::edit_membership(wishbone::types::Change::counted(
        &mut h,
        1,
        vec![],
        vec![ids[0].clone()],
    ))?;
    let x = h.result_in(SAME_OBJ).convert(U8)?.finish();
    assert_eq!(
        x.borrow_histogram().read_component(Canonical([1]))?,
        number(127)?
    );
    Ok(())
}
