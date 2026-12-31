//! Canonical left folds and fixed-endpoint terms.
use std::ops::Bound::Included;
use wishbone::{Reason, Result, geometry::*, graph::*, prelude::*};
fn axis(set: &IndexSet) -> Result<Axis> {
    Axis::new(
        set.members().len(),
        Some((set, set.members().to_vec())),
        None,
    )
}
fn edge(id: &Index, a: &Index, b: &Index) -> Edge {
    Edge {
        index: id.clone(),
        endpoints: vec![
            (a.clone(), Endpoint::Undirected),
            (b.clone(), Endpoint::Undirected),
        ],
    }
}
type Field<T> = Family<Scalar<Real, T>, 1>;
#[test]
fn visits() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let v = IndexSet::new(["A", "B", "C", "D"])?;
    let e = IndexSet::new(["AB", "BC"])?;
    let m = v.members();
    let ids = e.members();
    let g = Graph::<Undirected, Binary>::from_edges(
        v.clone(),
        [edge(&ids[0], &m[0], &m[1]), edge(&ids[1], &m[1], &m[2])],
    )?;
    let vi = |x| Scalar::<Real, I8>::__literal([x]).unwrap();
    let rev = Axis::new(4, Some((&v, m.iter().rev().cloned().collect())), None)?;
    let values: Field<I8> = Family::new(rev.clone(), [], Values([0, -2, 1, 4].map(vi)))?;
    let weights: Field<I8> = Family::new(axis(&e)?, [], Values([2, 3].map(vi)))?;
    let mut totals: Field<I8> = Family::new(axis(&v)?, [], Values([10, 20, 30, 11].map(vi)))?;
    let mut builds = 0;
    let terms: Field<I8> = (&g)
        .result_in(NEW_OBJ)
        .map_edges(|pair| {
            builds += 1;
            let left = pair.endpoint_value(Position(1), &values);
            let right = pair.endpoint_value(Position(2), &values);
            left.scalar_subtraction(&right)
                .scalar_multiplication(pair.edge_value(&weights))
        })?
        .finish();
    assert_eq!(builds, 1);
    assert_eq!(terms.read_component(Flat(1))?, vi(6));
    assert_eq!(terms.read_component(Flat(2))?, vi(9));
    (&mut totals)
        .result_in(SAME_OBJ)
        .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
            let term = visit.edge_value(&terms);
            visit
                .receiver_endpoint_position()
                .equal(&Position(1))
                .choose(sum.scalar_addition(&term), sum.scalar_subtraction(&term))
        })?
        .finish();
    for (i, x) in [16, 23, 21, 11].into_iter().enumerate() {
        assert_eq!(totals.read_component(Flat(i + 1))?, vi(x))
    }
    let initial: Field<I8> = Family::new(rev.clone(), [], Fill(vi(0)))?;
    let other = (&initial)
        .result_in(NEW_OBJ)
        .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
            sum.scalar_addition(
                visit
                    .edge_value(&weights)
                    .scalar_multiplication(visit.neighbor_value(&values)),
            )
        })?
        .finish();
    for (i, x) in [0, 3, 2, 2].into_iter().enumerate() {
        assert_eq!(other.read_component(Flat(i + 1))?, vi(x))
    }
    let over: Field<I8> = Family::new(axis(&e)?, [], Values([20, -20].map(vi)))?;
    totals.write_component(Flat(2), vi(120))?;
    let error = (&mut totals)
        .result_in(SAME_OBJ)
        .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
            sum.scalar_addition(visit.edge_value(&over))
        })
        .unwrap_err();
    assert_eq!(error.coordinate, [2]);
    assert_eq!(error.reason, Reason::Overflow);
    assert!(error.detail.contains("visit 1"));
    assert_eq!(totals.read_component(Flat(1))?, vi(16));
    assert_eq!(terms.read_component(Flat(1))?, vi(6));
    let ok = (&totals)
        .result_in(NEW_OBJ)
        .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
            let bad = sum.scalar_division(&vi(0));
            visit.neighbor_value(&values).is_finite().choose(&sum, bad)
        })?
        .finish();
    assert_eq!(ok.read_component(Flat(2))?, vi(120));
    let bad: Result<_> = (&g)
        .result_in(NEW_OBJ)
        .map_edges::<FieldMember, 1>(|pair| pair.edge_value(&terms).scalar_division(&vi(0)));
    assert_eq!(bad.unwrap_err().coordinate, [1]);
    let points: Family<Vector<Real, I8>> = Family::new(
        axis(&v)?,
        Axis::new(1, None, None)?,
        Values([0, 1, 2, 5].map(vi)),
    )?;
    let pairs = (&points)
        .result_in(NEW_OBJ)
        .unordered_pairs_by_distance(Distance::EUCLIDEAN, Included(&vi(1)), Included(&vi(1)))?
        .finish();
    let x = (&initial)
        .result_in(NEW_OBJ)
        .ordered_neighborhood_reduction(&pairs, |sum, visit| {
            sum.scalar_addition(visit.neighbor_value(&values))
        })?
        .finish();
    for (i, n) in [0, 1, 2, 1].into_iter().enumerate() {
        assert_eq!(x.read_component(Flat(i + 1))?, vi(n))
    }
    assert!(
        (&initial)
            .result_in(NEW_OBJ)
            .ordered_neighborhood_reduction(&pairs, |s, v| s
                .scalar_addition(v.edge_value(&weights)))
            .is_err()
    );
    let looped = Graph::<Undirected, Binary>::from_edges(
        v.clone(),
        [edge(&ids[0], &m[0], &m[0]), edge(&ids[1], &m[0], &m[1])],
    )?;
    let x = (&initial)
        .result_in(NEW_OBJ)
        .ordered_neighborhood_reduction((&looped, Traversal::EITHER), |sum, visit| {
            sum.scalar_addition(visit.edge_value(&weights))
        })?
        .finish();
    assert_eq!(x.read_component(Flat(4))?, vi(7));
    let signed: Field<I8> = Family::new(axis(&v)?, [], Values([0, -128, 0, 0].map(vi)))?;
    let g = Graph::<Undirected, Binary>::from_edges(v.clone(), [edge(&ids[0], &m[0], &m[1])])?;
    let x = (&signed)
        .result_in(NEW_OBJ)
        .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
            visit
                .receiver_endpoint_position()
                .equal(&Position(1))
                .choose(
                    sum.scalar_addition(&vi(-128)),
                    sum.scalar_subtraction(&vi(-128)),
                )
        })?
        .finish();
    assert_eq!(x.read_component(Flat(1))?, vi(-128));
    assert_eq!(x.read_component(Flat(2))?, vi(0));
    let x = (&points)
        .result_in(NEW_OBJ)
        .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, visit| {
            sum.componentwise_addition(visit.neighbor_value(&points), Pairing::ALIGNED)
        })?
        .finish();
    assert_eq!(x.read_component(Flat(1))?, vi(1));
    large()?;
    Ok(())
}
type FieldMember = Scalar<Real, I8>;
fn large() -> Result<()> {
    let n = 20003usize;
    let v = IndexSet::new(0..n as i64)?;
    let e = IndexSet::new(0..(2 * n) as i64)?;
    let m = v.members();
    let edges: Vec<_> = [1, 17]
        .into_iter()
        .flat_map(|d| (0..n).rev().map(move |i| (i, (i + d) % n)))
        .collect();
    let graph = Graph::<Undirected, Binary>::from_edges(
        v.clone(),
        edges
            .iter()
            .enumerate()
            .map(|(k, &(i, j))| edge(&e.members()[k], &m[i], &m[j])),
    )?;
    macro_rules! check {
        ($ty:ty,$f:ty) => {{
            let num = |x| Scalar::<Real, $ty>::__literal([x]).unwrap();
            let mut expected = vec![0.0 as $f; n];
            let weights: Vec<_> = edges
                .iter()
                .map(|&(i, j)| {
                    let w = (i % 23) as $f / 29.0;
                    if j % 3 == 0 {
                        expected[i] += w
                    }
                    if i % 3 == 0 {
                        expected[j] += w
                    }
                    num(w)
                })
                .collect();
            let fields: Field<$ty> = Family::new(
                axis(&v)?,
                [],
                Values(
                    (0..n)
                        .map(|i| num(if i % 3 == 0 { 1. } else { 0. }))
                        .collect::<Vec<_>>(),
                ),
            )?;
            let w: Field<$ty> = Family::new(axis(&e)?, [], Values(weights))?;
            let zero: Field<$ty> = Family::new(axis(&v)?, [], Fill(num(0.)))?;
            let x = (&zero)
                .result_in(NEW_OBJ)
                .ordered_neighborhood_reduction((&graph, Traversal::EITHER), |sum, v| {
                    sum.scalar_addition(
                        v.edge_value(&w)
                            .scalar_multiplication(v.neighbor_value(&fields)),
                    )
                })?
                .scalar_division(&num(4.))?
                .finish();
            for (i, &v) in expected.iter().enumerate() {
                assert_eq!(x.read_component(Flat(i + 1))?, num(v / 4.))
            }
        }};
    }
    check!(F32, f32);
    check!(F64, f64);
    Ok(())
}
