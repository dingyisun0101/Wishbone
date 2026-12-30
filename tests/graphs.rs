//! Edge identities, sparse occurrence reconstruction and typed numerical attributes.
use wishbone::*;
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
            .scale(&scalar!(Real, I8, -64)?)
            .unwrap_err()
            .coordinate,
        [2]
    );
    assert_eq!(w.read(Address::flat(1))?, scalar!(Real, I8, 2)?);
    (&mut w)
        .result_in(SAME_OBJ)
        .scale(&scalar!(Real, I8, 3)?)?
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
            .read(Address::flat(2))?,
        scalar!(Real, I8, -6)?
    );
    let mut rep = (&graph)
        .result_in(NEW_OBJ)
        .represent(Occurrences, Fidelity::LOSSLESS)?
        .finish();
    rep.tensor.write(Address::flat(1), scalar!(Real, U8, 0)?)?;
    assert!(Graph::<Directed, Binary>::new(rep, Interpretation::OCCURRENCES).is_err());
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
    assert!(
        Graph::<Directed, Binary>::from_edges(v.clone(), [edges[0].clone(), edges[0].clone()])
            .is_err()
    );
    macro_rules! empty {
        ($d:ty,$a:ty) => {
            let g = Graph::<$d, $a>::from_edges(v.clone(), Vec::<Edge>::new())?;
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
