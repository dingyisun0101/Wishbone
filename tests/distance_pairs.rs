//! Exact inclusion tests and preservation of identities in derived relations.
use std::ops::Bound::{Excluded, Included, Unbounded};
use wishbone::{Category, Result, geometry::*, graph::*, prelude::*, serialization::*};

fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}

fn labelled(p: &UnorderedPairs) -> Vec<(&Index, &Index)> {
    p.into_iter()
        .map(|pair| {
            let (Identity(i), Identity(j)) = pair else {
                panic!("missing label")
            };
            (i, j)
        })
        .collect()
}

#[test]
fn exact_membership_and_reconstruction() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let z = scalar!(Real, F32, 0.)?;
    let a = scalar!(Real, F32, 1.)?;
    let b = scalar!(Real, F32, 2.)?;
    let indices = IndexSet::new(["D", "A", "B", "C", "inactive"])?;
    let m = indices.members();
    let order = vec![m[1].clone(), m[2].clone(), m[3].clone(), m[0].clone()];
    let members = Axis::new(4, Some((&indices, order.clone())), Some("i"))?;
    let mut points: Family<Vector<Real, F32>> =
        Family::new(members.clone(), axis(1)?, Values([z, z, a, b]))?;
    let search = |l: std::ops::Bound<&Scalar<Real, F32>>,
                  u: std::ops::Bound<&Scalar<Real, F32>>| {
        (&points)
            .result_in(NEW_OBJ)
            .unordered_pairs_by_distance(Distance::EUCLIDEAN, l, u)
            .map(|x| x.finish())
    };
    let open = search(Excluded(&z), Excluded(&b))?;
    assert_eq!(
        labelled(&open),
        [(&m[1], &m[3]), (&m[2], &m[3]), (&m[3], &m[0])]
    );
    assert_eq!(search(Included(&z), Excluded(&b))?.describe().count, 4);
    assert_eq!(search(Excluded(&z), Included(&b))?.describe().count, 5);
    assert_eq!(search(Unbounded, Unbounded)?.describe().count, 6);
    let coincident = search(Included(&z), Included(&z))?;
    assert_eq!(labelled(&coincident), [(&m[1], &m[2])]);
    assert_eq!(coincident.neighbors(Position(4))?.count(), 0);
    assert_eq!(search(Excluded(&z), Included(&z))?.describe().count, 0);
    assert!(search(Included(&a), Excluded(&z)).is_err());
    assert!(search(Unbounded, Included(&scalar!(Real,F32,bits 0x7f800000)?)).is_err());
    assert!(search(Included(&scalar!(Real, F32, -1.)?), Unbounded).is_err());
    let adj = open
        .neighbors(Identity(&m[3]))?
        .map(|c| match c {
            Identity(i) => i,
            _ => panic!(),
        })
        .collect::<Vec<_>>();
    assert_eq!(adj, [&m[1], &m[2], &m[0]]);
    assert!(open.neighbors(Identity(&m[4])).is_err());
    assert!(open.neighbors(Position(0)).is_err());
    let other = IndexSet::new(["C"])?;
    assert!(open.neighbors(Identity(&other.members()[0])).is_err());

    let ids = IndexSet::new(["x", "y", "z"])?;
    let g = Graph::<Undirected, Binary>::new(
        &open,
        Interpretation::UNORDERED_PAIRS(VertexIds::FROM_AXIS, EdgeIds::Ordered(ids.clone())),
    )?;
    assert_eq!(g.records().vertices.members(), order);
    assert_eq!(g.records().edges, ids);
    assert_eq!(g.records().incidences.len(), 6);
    assert!(
        Graph::<Undirected, Binary>::new(
            &open,
            Interpretation::UNORDERED_PAIRS(VertexIds::FROM_AXIS, EdgeIds::Ordered(other))
        )
        .is_err()
    );
    let isolated = Graph::<Undirected, Binary>::new(
        &coincident,
        Interpretation::UNORDERED_PAIRS(VertexIds::FROM_AXIS, EdgeIds::FRESH),
    )?;
    assert_eq!(isolated.records().vertices.members().len(), 4);
    assert_eq!(isolated.records().edges.members().len(), 1);

    let snap = Dataset::new(
        [
            ("points", &points as &dyn Capture),
            ("pairs", &open),
            ("axis", &members),
        ],
        Metadata::new(),
    )?
    .serialize(Purpose::CHECKPOINT)?;
    let mut restored =
        Snapshot::from_parts(snap.parts())?.deserialize(Roots::ALL, Restore::WORKING)?;
    let rel = restored.take::<UnorderedPairs>("pairs")?;
    let axes = restored.take::<Axis>("axis")?;
    let source = restored.take::<Family<Vector<Real, F32>>>("points")?;
    assert_eq!(rel.describe().axis, &axes);
    assert_ne!(open.describe().id, rel.describe().id);
    let recomputed = (&source)
        .result_in(NEW_OBJ)
        .unordered_pairs_by_distance(Distance::EUCLIDEAN, Excluded(&z), Excluded(&b))?
        .finish();
    assert_eq!(labelled(&rel), labelled(&recomputed));
    let subset = Selection([AxisSelection::members([4usize, 3, 1])]);
    let selection: Family<Vector<Real, F32>, 2, View<'_, Real, F32, 2>> =
        (&points).borrow_members(subset.clone(), Access::READ)?;
    let reversed = (&selection)
        .result_in(NEW_OBJ)
        .unordered_pairs_by_distance(Distance::EUCLIDEAN, Excluded(&z), Excluded(&b))?
        .finish();
    assert_eq!(labelled(&reversed), [(&m[0], &m[3]), (&m[3], &m[1])]);
    let mut change: Family<Vector<Real, F32>, 2, ViewMut<'_, Real, F32, 2>> =
        (&mut points).borrow_members(subset, Access::WRITE)?;
    change.write_component(Canonical([2, 1]), z)?;
    assert_eq!(open.describe().count, 3);
    assert_eq!(
        (&points)
            .result_in(NEW_OBJ)
            .unordered_pairs_by_distance(Distance::EUCLIDEAN, Excluded(&z), Excluded(&b))?
            .finish()
            .describe()
            .count,
        0
    );

    // These pairs would be lost by rounded subtraction or squaring.
    for values in [
        [scalar!(Real,F32,bits 0x32800000)?, a],
        [z, scalar!(Real,F32,bits 0x0d800000)?],
    ] {
        let input: Family<Vector<Real, F32>> = Family::new(axis(2)?, axis(1)?, Values(values))?;
        let pairs = (&input)
            .result_in(NEW_OBJ)
            .unordered_pairs_by_distance(Distance::EUCLIDEAN, Excluded(&z), Excluded(&a))?
            .finish();
        assert!(matches!(
            pairs.into_iter().next(),
            Some((Position(1), Position(2)))
        ));
        let graph = Graph::<Undirected, Binary>::new(
            &pairs,
            Interpretation::UNORDERED_PAIRS(
                VertexIds::ByPosition(IndexSet::new(["a", "b"])?),
                EdgeIds::FRESH,
            ),
        )?;
        assert_eq!(graph.records().incidences.len(), 2);
        assert!(
            Graph::<Undirected, Binary>::new(
                &pairs,
                Interpretation::UNORDERED_PAIRS(VertexIds::FROM_AXIS, EdgeIds::FRESH)
            )
            .is_err()
        );
    }
    let complex: Family<Vector<Complex, I8>> = Family::new(
        axis(2)?,
        axis(1)?,
        Values([scalar!(Complex, I8, 0, 0)?, scalar!(Complex, I8, 3, 4)?]),
    )?;
    let five = scalar!(Real, I8, 5)?;
    assert_eq!(
        (&complex)
            .result_in(NEW_OBJ)
            .unordered_pairs_by_distance(Distance::EUCLIDEAN, Included(&five), Included(&five))?
            .finish()
            .describe()
            .count,
        1
    );
    let wide: Family<Vector<Real, I128>> = Family::new(
        axis(2)?,
        axis(1)?,
        Values([
            scalar!(Real, I128, -170141183460469231731687303715884105728)?,
            scalar!(Real, I128, 170141183460469231731687303715884105727)?,
        ]),
    )?;
    assert_eq!(
        (&wide)
            .result_in(NEW_OBJ)
            .unordered_pairs_by_distance(
                Distance::EUCLIDEAN,
                Excluded(&scalar!(
                    Real,
                    I128,
                    170141183460469231731687303715884105727
                )?),
                Unbounded
            )?
            .finish()
            .describe()
            .count,
        1
    );
    for n in 0..5 {
        let empty: Family<Vector<Real, F32>> = Family::new(axis(n)?, axis(0)?, Fill(z))?;
        assert_eq!(
            (&empty)
                .result_in(NEW_OBJ)
                .unordered_pairs_by_distance(Distance::EUCLIDEAN, Included(&z), Included(&z))?
                .finish()
                .describe()
                .count,
            n * n.saturating_sub(1) / 2
        );
    }
    let invalid: Family<Vector<Real, F32>> =
        Family::new(axis(1)?, axis(1)?, Fill(scalar!(Real,F32,bits 0x7fc00000)?))?;
    let err = (&invalid)
        .result_in(NEW_OBJ)
        .unordered_pairs_by_distance(Distance::EUCLIDEAN, Unbounded, Unbounded)
        .unwrap_err();
    assert_eq!(err.category, Category::Arithmetic);
    assert_eq!(err.coordinate, [1, 1]);
    let empty = Axis::new(0, Some((&indices, vec![])), None)?;
    let source: Family<Vector<Real, F32>> = Family::new(empty, axis(1)?, Fill(z))?;
    let relation = (&source)
        .result_in(NEW_OBJ)
        .unordered_pairs_by_distance(Distance::EUCLIDEAN, Unbounded, Unbounded)?
        .finish();
    let graph = Graph::<Undirected, Binary>::new(
        &relation,
        Interpretation::UNORDERED_PAIRS(VertexIds::FROM_AXIS, EdgeIds::FRESH),
    )?;
    let wrong = Graph::<Undirected, Binary>::new(
        &relation,
        Interpretation::UNORDERED_PAIRS(
            VertexIds::ByPosition(IndexSet::new(Vec::<i64>::new())?),
            EdgeIds::FRESH,
        ),
    );
    assert!(wrong.is_err());
    assert!(graph.records().vertices.members().is_empty());
    exhaustive()?;
    reference_trajectory()
}

// The 12-point reference in the contract. Compare every edge with the
// independently enumerated exact binary64 pairs at each observation.
fn reference_trajectory() -> Result<()> {
    let ids = IndexSet::new(0_i64..12)?;
    let expected = [
        vec![
            (0, 1),
            (0, 2),
            (1, 2),
            (1, 3),
            (2, 3),
            (2, 4),
            (3, 4),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 6),
            (5, 7),
            (6, 7),
            (6, 8),
            (7, 8),
            (7, 9),
            (8, 9),
            (8, 10),
            (9, 10),
            (9, 11),
            (10, 11),
        ],
        vec![
            (0, 2),
            (2, 3),
            (2, 4),
            (3, 4),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 6),
            (6, 8),
            (8, 9),
            (8, 10),
            (9, 10),
            (9, 11),
            (10, 11),
        ],
        vec![
            (3, 4),
            (3, 5),
            (4, 5),
            (4, 6),
            (5, 6),
            (6, 8),
            (8, 9),
            (8, 10),
            (9, 10),
            (9, 11),
            (10, 11),
        ],
    ];
    for (step, edges) in expected.iter().enumerate() {
        let mut keys = Vec::new();
        let mut values = Vec::new();
        for i in 0..12 {
            if i == 7 && step != 0 {
                continue;
            }
            keys.push(ids.members()[i].clone());
            let coords = if (1..=step).contains(&i) {
                [20., 20.]
            } else {
                [i as f64 * 0.31, (i % 3) as f64 * 0.2]
            };
            for c in coords {
                values.push(Scalar::<Real, F64>::__bits([u128::from(c.to_bits())])?);
            }
        }
        let input: Family<Vector<Real, F64>> = Family::new(
            Axis::new(keys.len(), Some((&ids, keys)), None)?,
            axis(2)?,
            Values(values),
        )?;
        let pairs = (&input)
            .result_in(NEW_OBJ)
            .unordered_pairs_by_distance(
                Distance::EUCLIDEAN,
                Excluded(&scalar!(Real, F64, 0.)?),
                Excluded(&scalar!(Real, F64, 0.75)?),
            )?
            .finish();
        assert_eq!(
            labelled(&pairs),
            edges
                .iter()
                .map(|&(i, j)| (&ids.members()[i], &ids.members()[j]))
                .collect::<Vec<_>>()
        );
    }
    Ok(())
}

// Each ordering of four coordinates with repeats, including isolated members.
fn exhaustive() -> Result<()> {
    let values = [
        scalar!(Real, I8, 0)?,
        scalar!(Real, I8, 1)?,
        scalar!(Real, I8, 2)?,
    ];
    for code in 0..81usize {
        let positions: [usize; 4] = std::array::from_fn(|i| code / 3usize.pow(i as u32) % 3);
        let points: Family<Vector<Real, I8>> =
            Family::new(axis(4)?, axis(1)?, Values(positions.map(|i| values[i])))?;
        for lo in 0..=2 {
            for hi in lo..=2 {
                for l in [false, true] {
                    for u in [false, true] {
                        let bound = |i: usize, inc| {
                            if inc {
                                Included(&values[i])
                            } else {
                                Excluded(&values[i])
                            }
                        };
                        let pairs = (&points)
                            .result_in(NEW_OBJ)
                            .unordered_pairs_by_distance(
                                Distance::EUCLIDEAN,
                                bound(lo, l),
                                bound(hi, u),
                            )?
                            .finish();
                        let mut expected = Vec::new();
                        for i in 0..4 {
                            for j in i + 1..4 {
                                let d = positions[i].abs_diff(positions[j]);
                                if (d > lo || l && d == lo) && (d < hi || u && d == hi) {
                                    expected.push((i + 1, j + 1));
                                }
                            }
                        }
                        let observed = (&pairs)
                            .into_iter()
                            .map(|(i, j)| match (i, j) {
                                (Position(i), Position(j)) => (i, j),
                                _ => unreachable!(),
                            })
                            .collect::<Vec<_>>();
                        assert_eq!(observed, expected);
                        for i in 1..=4 {
                            let neighbors = pairs
                                .neighbors(Position(i))?
                                .map(|x| match x {
                                    Position(j) => j,
                                    _ => unreachable!(),
                                })
                                .collect::<Vec<_>>();
                            let expected = (1..=4)
                                .filter(|&j| expected.contains(&(i.min(j), i.max(j))))
                                .collect::<Vec<_>>();
                            assert_eq!(neighbors, expected);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
