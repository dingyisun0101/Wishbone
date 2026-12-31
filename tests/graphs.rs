//! Edge identities, sparse occurrence reconstruction and typed numerical attributes.
use wishbone::{
    Category, Result,
    graph::projection::{Adjacency, AdjacencyAxes, Endpoints, LoopCount, Loss, Projection},
    graph::*,
    prelude::*,
    runtime::*,
    storage::Layout,
};
#[test]
fn graph_round_trips() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let v = IndexSet::new(["A", "B", "C"])?;
    let a = v.index("A")?;
    let b = v.index("B")?;
    let c = v.index("C")?;
    let e = IndexSet::new([1, 2, 3])?;
    let edges = [
        (e.index(1)?, a.clone(), b.clone()),
        (e.index(2)?, a.clone(), b.clone()),
        (e.index(3)?, b.clone(), b.clone()),
    ];
    let mut graph = Graph::<Directed, Binary>::from_edges(v.clone(), edges.clone())?;
    let another = Graph::<Directed, Binary>::from_edges(v.clone(), edges.clone())?;
    assert_ne!(
        graph.records().incidences[0].index,
        another.records().incidences[0].index
    );
    assert_eq!(graph.incidences(&b, RoleFilter::ALL)?.len(), 4);
    assert!(graph.neighbors(&c, Traversal::EITHER)?.is_empty());
    assert_eq!(graph.neighbors(&a, Traversal::OUTGOING)?.len(), 2);
    let key = AttributeKey::<Real, I8, 1>::new("weight")?;
    let weights = Tensor::new(
        [Axis::new(3, Some((&e, e.members().to_vec())), None)?],
        Values([
            scalar!(Real, I8, 2)?,
            scalar!(Real, I8, -2)?,
            scalar!(Real, I8, 0)?,
        ]),
    )?;
    graph.edit(|r| r.set_attribute(Entity::Edges, key, weights))?;
    // Reverse both vertex and edge orders in just the tail matrix.
    let mut endpoints = (&graph)
        .result_in(NEW_OBJ)
        .represent(Endpoints, Fidelity::LOSSLESS)?
        .finish();
    let loop_edge = e.index(3)?;
    let loop_entry = ByIndex([&b, &loop_edge]);
    assert_eq!(
        endpoints.tail.read_component(loop_entry)?,
        scalar!(Real, U64, 1)?
    );
    assert_eq!(
        endpoints.head.read_component(loop_entry)?,
        scalar!(Real, U64, 1)?
    );
    let order = Selection([
        AxisSelection::members([3, 2, 1]),
        AxisSelection::members([3, 2, 1]),
    ]);
    let tail = (&endpoints.tail.as_tensor())
        .result_in(NEW_OBJ)
        .extract_slice::<Tensor<_, _, 2>>(order)?
        .finish();
    endpoints.tail =
        Matrix::from_tensor(tail, [Role::ROW, Role::COLUMN], Property::GENERAL).unwrap();
    let restored = Graph::<Directed, Binary>::new(endpoints, Interpretation::ENDPOINTS)?;
    let occurrences = (&restored)
        .result_in(NEW_OBJ)
        .represent(Occurrences, Fidelity::LOSSLESS)?
        .finish();
    let restored = Graph::<Directed, Binary>::new(occurrences, Interpretation::OCCURRENCES)?;
    assert_eq!(restored.records().incidences, graph.records().incidences);
    assert_eq!(restored.records().vertices.members(), v.members());
    for i in 1..=3 {
        let edge = e.index(i)?;
        let at = ByIndex([&edge]);
        assert_eq!(
            restored
                .attribute(Entity::Edges, key, Access::READ)?
                .read_component(at)?,
            graph
                .attribute(Entity::Edges, key, Access::READ)?
                .read_component(at)?
        );
    }
    let signed = (&graph)
        .result_in(NEW_OBJ)
        .represent(Incidence::SIGNED, Fidelity::LOSSLESS)?
        .finish();
    assert_eq!(
        signed.matrix.read_component(loop_entry)?,
        scalar!(Real, I64, 0)?
    );
    let restored = Graph::<Directed, Binary>::new(signed, Interpretation::INCIDENCE)?;
    assert_eq!(restored.records().incidences, graph.records().incidences);
    let mut counts = (&graph)
        .result_in(NEW_OBJ)
        .represent(Incidence::COUNTS, Fidelity::LOSSLESS)?
        .finish();
    assert_eq!(
        counts.matrix.read_component(loop_entry)?,
        scalar!(Real, U64, 2)?
    );
    counts
        .matrix
        .write_component(loop_entry, scalar!(Real, U64, 0)?)?;
    assert_eq!(
        Graph::<Directed, Binary>::new(counts, Interpretation::INCIDENCE)
            .unwrap_err()
            .category,
        Category::Constraint
    );
    let mut endpoints = (&graph)
        .result_in(NEW_OBJ)
        .represent(Endpoints, Fidelity::LOSSLESS)?
        .finish();
    endpoints
        .head
        .write_component(Canonical([3, 1]), scalar!(Real, U64, 1)?)?;
    assert!(Graph::<Directed, Binary>::new(endpoints, Interpretation::ENDPOINTS).is_err());
    let spec =
        |allowed: Vec<Loss>| Projection::new(AdjacencyAxes::SOURCE_ROWS, LoopCount::ONCE, allowed);
    let multiplicity = (&graph)
        .result_in(NEW_OBJ)
        .represent(
            Adjacency::MULTIPLICITY,
            spec(vec![Loss::Identities, Loss::Attributes]),
        )?
        .finish();
    assert_eq!(
        multiplicity.matrix.read_component(ByIndex([&a, &b]))?,
        scalar!(Real, U64, 2)?
    );
    assert_eq!(
        multiplicity.matrix.read_component(ByIndex([&b, &b]))?,
        scalar!(Real, U64, 1)?
    );
    assert_eq!(
        multiplicity.matrix.read_component(ByIndex([&c, &c]))?,
        scalar!(Real, U64, 0)?
    );
    let weights = || Adjacency::weight(key, Reduction::SUM);
    let mut allowed = vec![Loss::Identities, Loss::Multiplicity, Loss::Weights];
    let err = (&graph)
        .result_in(NEW_OBJ)
        .represent(weights(), spec(allowed.clone()))
        .unwrap_err();
    assert_eq!(err.category, Category::InformationLoss);
    assert!(err.detail.contains("Connectivity"));
    allowed.push(Loss::Connectivity);
    let projection = (&graph)
        .result_in(NEW_OBJ)
        .represent(weights(), spec(allowed.clone()))?
        .finish();
    assert_eq!(projection.losses, allowed.into_iter().collect());
    for pos in 1..=9 {
        assert_eq!(
            projection.matrix.read_component(Flat(pos))?,
            scalar!(Real, I8, 0)?
        );
    }
    assert_eq!(graph.records().incidences.len(), 6);
    let bad_key = AttributeKey::<Complex, I8, 1>::new("weight")?;
    assert_eq!(
        graph
            .attribute(Entity::Edges, bad_key, Access::READ)
            .unwrap_err()
            .category,
        Category::Type
    );
    let mut w = (&mut graph).attribute(Entity::Edges, key, Access::WRITE)?;
    assert_eq!(
        (&mut w)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&scalar!(Real, I8, -64)?)
            .unwrap_err()
            .coordinate,
        [2]
    );
    assert_eq!(w.read_component(Flat(1))?, scalar!(Real, I8, 2)?);
    (&mut w)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&scalar!(Real, I8, 3)?)?
        .finish();
    let bad = graph.edit(|r| {
        r.incidences.remove(0);
        Ok(())
    });
    assert!(bad.is_err());
    let rep = (&graph)
        .result_in(NEW_OBJ)
        .represent(Occurrences, Fidelity::LOSSLESS)?
        .finish();
    assert_eq!(rep.tensor.describe().shape, [3, 3, 6]);
    assert_eq!(rep.tensor.describe().storage.layout, Layout::Sparse);
    let restored = Graph::<Directed, Binary>::new(rep, Interpretation::OCCURRENCES)?;
    assert_eq!(graph.records().incidences, restored.records().incidences);
    assert_eq!(
        restored
            .attribute(Entity::Edges, key, Access::READ)?
            .read_component(Flat(2))?,
        scalar!(Real, I8, -6)?
    );
    let mut rep = (&graph)
        .result_in(NEW_OBJ)
        .represent(Occurrences, Fidelity::LOSSLESS)?
        .finish();
    rep.tensor.write_component(Flat(1), scalar!(Real, U8, 0)?)?;
    assert!(Graph::<Directed, Binary>::new(rep, Interpretation::OCCURRENCES).is_err());
    // The weight order differs from the graph's edge order.
    let reversed = e.members().iter().rev().cloned().collect();
    let data = Tensor::new(
        [Axis::new(3, Some((&e, reversed)), None)?],
        Values([
            scalar!(Real, I8, 3)?,
            scalar!(Real, I8, 2)?,
            scalar!(Real, I8, 7)?,
        ]),
    )?;
    graph.edit(|r| r.set_attribute(Entity::Edges, key, data))?;
    let projected = (&graph)
        .result_in(NEW_OBJ)
        .represent(
            weights(),
            Projection::new(
                AdjacencyAxes::DESTINATION_ROWS,
                LoopCount::ONCE,
                [Loss::Identities, Loss::Multiplicity, Loss::Weights],
            ),
        )?
        .finish();
    assert_eq!(
        projected.matrix.read_component(Canonical([2, 1]))?,
        scalar!(Real, I8, 9)?
    );
    assert_eq!(
        projected.matrix.read_component(Canonical([2, 2]))?,
        scalar!(Real, I8, 3)?
    );
    assert_eq!(
        projected.matrix.read_component(Canonical([1, 2]))?,
        scalar!(Real, I8, 0)?
    );
    let undirected = Graph::<Undirected, Binary>::from_edges(
        v.clone(),
        [
            Edge {
                index: e.index(1)?,
                endpoints: vec![
                    (a.clone(), Endpoint::Undirected),
                    (b.clone(), Endpoint::Undirected),
                ],
            },
            Edge {
                index: e.index(2)?,
                endpoints: vec![
                    (b.clone(), Endpoint::Undirected),
                    (b.clone(), Endpoint::Undirected),
                ],
            },
        ],
    )?;
    let counts = (&undirected)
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
    for coords in [[1, 2], [2, 1]] {
        assert_eq!(
            counts.matrix.read_component(Canonical(coords))?,
            scalar!(Real, U64, 1)?
        );
    }
    assert_eq!(
        counts.matrix.read_component(Canonical([2, 2]))?,
        scalar!(Real, U64, 2)?
    );
    assert_eq!(
        (&undirected)
            .result_in(NEW_OBJ)
            .represent(Incidence::SIGNED, Fidelity::LOSSLESS)
            .unwrap_err()
            .category,
        Category::Constraint
    );
    let presence = (&undirected)
        .result_in(NEW_OBJ)
        .represent(
            Adjacency::PRESENCE,
            Projection::new(
                AdjacencyAxes::SOURCE_ROWS,
                LoopCount::TWICE,
                [Loss::Identities],
            ),
        )?
        .finish();
    assert_eq!(
        presence.matrix.read_component(Canonical([2, 2]))?,
        scalar!(Real, U8, 1)?
    );
    let hyper = Edge {
        index: e.index(1)?,
        endpoints: vec![
            (a.clone(), Endpoint::Tail),
            (a.clone(), Endpoint::Tail),
            (b.clone(), Endpoint::Head),
        ],
    };
    assert!(Graph::<Directed, Binary>::from_edges(v.clone(), [hyper.clone()]).is_err());
    let h = Graph::<Directed, Hyper>::from_edges(v.clone(), [hyper])?;
    assert_eq!(h.incidences(&a, RoleFilter::ALL)?.len(), 2);
    let endpoints = (&h)
        .result_in(NEW_OBJ)
        .represent(Endpoints, Fidelity::LOSSLESS)?
        .finish();
    assert_eq!(
        endpoints.tail.read_component(Flat(1))?,
        scalar!(Real, U64, 2)?
    );
    let signed = (&h)
        .result_in(NEW_OBJ)
        .represent(Incidence::SIGNED, Fidelity::LOSSLESS)?
        .finish();
    assert_eq!(
        signed.matrix.read_component(Flat(1))?,
        scalar!(Real, I64, -2)?
    );
    let members = (&h)
        .result_in(NEW_OBJ)
        .represent(Incidence::MEMBERSHIP, Fidelity::LOSSLESS)?
        .finish();
    assert_eq!(
        members.matrix.read_component(Flat(1))?,
        scalar!(Real, U8, 1)?
    );
    let restored = Graph::<Directed, Hyper>::new(members, Interpretation::INCIDENCE)?;
    assert_eq!(restored.records().incidences, h.records().incidences);
    assert!(
        Graph::<Directed, Binary>::from_edges(v.clone(), [edges[0].clone(), edges[0].clone()])
            .is_err()
    );
    macro_rules! empty {
        ($d:ty,$a:ty) => {
            let g = Graph::<$d, $a>::from_edges(v.clone(), Vec::<Edge>::new())?;
            let counts = (&g)
                .result_in(NEW_OBJ)
                .represent(Incidence::COUNTS, Fidelity::LOSSLESS)?
                .finish();
            let g = Graph::<$d, $a>::new(counts, Interpretation::INCIDENCE)?;
            let r = (&g)
                .result_in(NEW_OBJ)
                .represent(Occurrences, Fidelity::LOSSLESS)?
                .finish();
            let again = Graph::<$d, $a>::new(r, Interpretation::OCCURRENCES)?;
            assert_eq!(again.records().vertices.members(), v.members());
        };
    }
    empty!(Mixed, Hyper);
    empty!(Mixed, Binary);
    empty!(Directed, Hyper);
    empty!(Directed, Binary);
    empty!(Undirected, Hyper);
    empty!(Undirected, Binary);
    Ok(())
}
