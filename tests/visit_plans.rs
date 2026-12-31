//! An ordered traversal plan belongs to one successfully validated graph.
use wishbone::{Reason, Result, graph::*, prelude::*, runtime::*};

type Field = Family<Scalar<Real, I32>, 1>;

#[test]
fn directions_edits_and_eviction_share_only_the_current_topology() -> Result<()> {
    let rt = Runtime::DEFAULT.log_from(NORMAL).execute_on(CPU).start()?;
    let policy = rt.statistics().config();
    let nodes = IndexSet::new(0..3)?;
    let e = IndexSet::new(0..4)?;
    let ids = nodes.members();
    let edge =
        |i: usize, a: usize, b: usize| (e.members()[i].clone(), ids[a].clone(), ids[b].clone());
    let mut g = Graph::<Directed, Binary>::from_edges(
        nodes.clone(),
        [edge(0, 0, 1), edge(1, 0, 2), edge(2, 1, 1)],
    )?;
    let axis = Axis::new(3, Some((&nodes, ids.to_vec())), None)?;
    let num = |v| Scalar::<Real, I32>::__literal([v]).unwrap();
    let digits: Field = Family::new(axis.clone(), [], Values([1, 2, 3].map(num)))?;
    let zero: Field = Family::new(axis, [], Fill(num(0)))?;
    let check = |g: &Graph<Directed, Binary>, direction, expected: [i32; 3]| -> Result<()> {
        let folded = (&zero)
            .result_in(NEW_OBJ)
            .ordered_neighborhood_reduction((g, direction), |s, v| {
                s.scalar_multiplication(&num(10))
                    .scalar_addition(v.neighbor_value(&digits))
            })?
            .finish();
        for (i, expected) in expected.into_iter().enumerate() {
            assert_eq!(folded.read_component(Flat(i + 1))?, num(expected));
        }
        Ok(())
    };
    let live = rt.memory_usage().0;
    check(&g, Traversal::EITHER, [23, 122, 1])?;
    let retained = rt.memory_usage().0;
    assert!(retained > live);
    for _ in 0..4 {
        check(&g, Traversal::OUTGOING, [23, 2, 0])?;
        check(&g, Traversal::INCOMING, [0, 12, 1])?;
        assert_eq!(rt.memory_usage().0, retained);
    }
    assert!(
        g.edit(|r| {
            r.incidences.remove(0);
            Ok(())
        })
        .is_err()
    );
    assert_eq!(rt.memory_usage().0, retained);
    check(&g, Traversal::EITHER, [23, 122, 1])?;
    g.edit(|r| {
        r.incidences.swap(0, 2);
        r.insert_edge(edge(3, 2, 0))
    })?;
    assert_eq!(rt.memory_usage().0, live);
    check(&g, Traversal::OUTGOING, [32, 2, 1])?;
    check(&g, Traversal::EITHER, [323, 122, 11])?;
    rt.configure(policy.limit(RAM, bytes(live + 16)))?;
    assert_eq!(rt.memory_usage().0, live);
    let err = check(&g, Traversal::EITHER, [323, 122, 11]).unwrap_err();
    assert_eq!(err.reason, Reason::Capacity);
    rt.configure(policy)?;
    check(&g, Traversal::EITHER, [323, 122, 11])?;
    drop(g);
    assert_eq!(rt.memory_usage().0, live);
    Ok(())
}
