//! Recover the connectivity conveyed by counts without inferring any lost identity.
use wishbone::{
    Category, Result,
    graph::projection::{Adjacency, AdjacencyAxes, EdgeIds, LoopCount, Loss, Projection},
    graph::*,
    prelude::*,
    runtime::*,
    storage::Exceptions,
};

#[test]
fn directed_and_undirected_count_imports() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let vertices = IndexSet::new(["A", "B", "C"])?;
    let [a, b, c] = ["A", "B", "C"].map(|key| vertices.index(key).unwrap());
    let source = Axis::new(3, Some((&vertices, vertices.members().to_vec())), None)?;
    let destination = Axis::new(
        3,
        Some((&vertices, vec![c.clone(), a.clone(), b.clone()])),
        None,
    )?;
    let zero = scalar!(Real, U64, 0)?;
    let one = scalar!(Real, U64, 1)?;
    let two = scalar!(Real, U64, 2)?;
    // Rows C,A,B and columns A,B,C. Only B receives edges.
    let mut counts = Matrix::new(
        destination,
        source,
        Exceptions(zero, vec![(7, two), (8, one)]),
        Property::GENERAL,
    )?;
    let rule =
        |loops, ids| Interpretation::MULTIPLICITY(AdjacencyAxes::DESTINATION_ROWS, loops, ids);
    let directed = Graph::<Directed, Binary>::new(&counts, rule(LoopCount::ONCE, EdgeIds::FRESH))?;
    assert_eq!(directed.records().vertices.members(), vertices.members());
    assert_eq!(directed.records().incidences.len(), 6);
    assert_eq!(directed.neighbors(&a, Traversal::OUTGOING)?.len(), 2);
    assert_eq!(directed.neighbors(&b, Traversal::INCOMING)?.len(), 3);
    assert!(directed.neighbors(&c, Traversal::EITHER)?.is_empty());
    assert!(
        Graph::<Undirected, Binary>::new(&counts, rule(LoopCount::ONCE, EdgeIds::FRESH)).is_err()
    );
    assert!(
        Graph::<Directed, Binary>::new(&counts, rule(LoopCount::TWICE, EdgeIds::FRESH)).is_err()
    );
    counts.write_component(Flat(5), two)?;
    counts.write_component(Flat(8), two)?;
    let ids = IndexSet::new(["AB1", "AB2", "BB"])?;
    let undirected = Graph::<Undirected, Binary>::new(
        &counts,
        rule(LoopCount::TWICE, EdgeIds::Ordered(ids.clone())),
    )?;
    assert_eq!(undirected.records().edges.members(), ids.members());
    let loop_endpoints = undirected.incidences(&ids.index("BB")?, RoleFilter::ALL)?;
    assert_eq!(loop_endpoints.len(), 2);
    assert!(
        loop_endpoints
            .iter()
            .all(|i| i.vertex == b && i.role == Endpoint::Undirected)
    );
    assert!(
        Graph::<Undirected, Binary>::new(
            &counts,
            rule(
                LoopCount::TWICE,
                EdgeIds::Ordered(IndexSet::new(["wrong"])?)
            )
        )
        .is_err()
    );
    let projected = (&undirected)
        .result_in(NEW_OBJ)
        .represent(
            Adjacency::MULTIPLICITY,
            Projection::new(
                AdjacencyAxes::SOURCE_ROWS,
                LoopCount::TWICE,
                [Loss::Identities],
            ),
        )?
        .finish();
    for u in vertices.members() {
        for v in vertices.members() {
            let entry = ByIndex([u, v]);
            assert_eq!(
                counts.read_component(entry)?,
                projected.matrix.read_component(entry)?
            );
        }
    }
    let too_many = scalar!(Real, U64, 18_446_744_073_709_551_615)?;
    counts.write_component(Flat(7), too_many)?;
    let error =
        Graph::<Directed, Binary>::new(&counts, rule(LoopCount::ONCE, EdgeIds::FRESH)).unwrap_err();
    assert_eq!(error.category, Category::Resources);
    Ok(())
}
