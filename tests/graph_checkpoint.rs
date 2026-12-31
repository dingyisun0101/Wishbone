//! Restore declared graph types, isolated identities and heterogeneous edge attributes.
use wishbone::{
    Category, Result, graph::*, prelude::*, runtime::*, serialization::region::ImmutableRegion,
    serialization::*,
};
#[test]
fn graph_and_fields_share_the_restored_namespace() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let vertices = IndexSet::new(["A", "B", "C"])?;
    let edges = IndexSet::new(["e1", "e2", "loop"])?;
    let a = vertices.index("A")?;
    let b = vertices.index("B")?;
    let records = [
        (edges.index("e1")?, a.clone(), b.clone()),
        (edges.index("e2")?, a, b.clone()),
        (edges.index("loop")?, b.clone(), b),
    ];
    let mut graph = Graph::<Mixed, Hyper>::from_edges(vertices.clone(), records)?;
    let weights = AttributeKey::<Real, I16, 1>::new("weight")?;
    let phases = AttributeKey::<Complex, F64, 2>::new("phase")?;
    let scale = scalar!(Real, I16, 2)?;
    let phase = scalar!(Complex, F64, 0.5, -1.0)?;
    let axis = Axis::new(3, Some((&edges, edges.members().to_vec())), None)?;
    graph.edit(|r| {
        r.set_attribute(
            Entity::Edges,
            weights,
            Tensor::new(
                [axis.clone()],
                Values([scale, scalar!(Real, I16, -2)?, scalar!(Real, I16, 0)?]),
            )?,
        )?;
        r.set_attribute(
            Entity::Edges,
            phases,
            Tensor::new([axis, Axis::new(2, None, None)?], Fill(phase))?,
        )
    })?;
    let occurrence = graph.records().incidences[0].index.clone();
    let snap = Dataset::new(
        [
            ("graph", &graph as &dyn Capture),
            ("vertices", &vertices),
            ("edge", &edges.index("e1")?),
            ("occurrence", &occurrence),
        ],
        Metadata::new(),
    )?
    .serialize(Purpose::CHECKPOINT)?;
    let description = snap.describe();
    assert_eq!(description.version, "v0.1");
    let info = &description.roots["graph"];
    assert_eq!(
        info.form,
        ObjectForm::Graph {
            directed: true,
            undirected: true,
            binary: false,
            comparison: None
        }
    );
    assert_eq!(info.shape, [3, 3, 6]);
    let check = snap.verify(Roots::Named(&["graph"]))?;
    assert_eq!((check.objects, check.regions), (1, 3));
    let parts = snap.parts();
    assert_eq!(parts.regions.len(), 6);
    // A verified graph can be supplied alone, including its attributes.
    let mut selected = parts.clone();
    selected
        .regions
        .retain(|name, _| name == "graph" || info.attributes.iter().any(|a| a.2 == name));
    let request = || Roots::Named(&["graph"]);
    let only_graph = Snapshot::from_parts((selected.clone(), request()))?;
    assert!(only_graph.describe().roots["graph"].available);
    assert!(!only_graph.describe().roots["vertices"].available);
    let read = only_graph.deserialize(request(), Restore::READ)?;
    assert_eq!(
        read.get::<Graph<Mixed, Hyper>>("graph")?
            .records()
            .incidences
            .len(),
        6
    );
    assert!(only_graph.deserialize(Roots::ALL, Restore::READ).is_err());
    assert!(only_graph.verify(Roots::ALL).is_err());
    let dependency = info.attributes[0].2;
    selected.regions.remove(dependency);
    assert_eq!(
        Snapshot::from_parts((selected, request()))
            .unwrap_err()
            .detail,
        dependency
    );
    // Unrequested bytes cannot leak into a subsequent restore.
    let mut extra = parts.clone();
    extra
        .regions
        .insert("vertices".into(), ImmutableRegion::new(vec![0]));
    let filtered = Snapshot::from_parts((extra, request()))?;
    assert_eq!(filtered.parts().regions.len(), 3);
    assert!(
        filtered
            .deserialize(Roots::Named(&["vertices"]), Restore::READ)
            .is_err()
    );
    let checked = Snapshot::from_parts(parts.clone())?;
    let mut data = checked.deserialize(Roots::ALL, Restore::WORKING)?;
    assert!(data.take::<Graph<Directed, Binary>>("graph").is_err());
    let mut g = data.take::<Graph<Mixed, Hyper>>("graph")?;
    assert_eq!(g.records().incidences.len(), 6);
    assert_eq!(
        &g.records().incidences[0].index,
        data.get::<Index>("occurrence")?
    );
    assert_eq!(&g.records().incidences[0].edge, data.get::<Index>("edge")?);
    let isolated = data.get::<IndexSet>("vertices")?.index("C")?;
    assert!(g.incidences(&isolated, RoleFilter::ALL)?.is_empty());
    let wrong = AttributeKey::<Real, I8, 1>::new("weight")?;
    assert_eq!(
        g.attribute(Entity::Edges, wrong, Access::READ)
            .unwrap_err()
            .category,
        Category::Type
    );
    assert_eq!(
        g.attribute(Entity::Edges, weights, Access::READ)?
            .read_component(Flat(1))?,
        scale
    );
    let mut w = (&mut g).attribute(Entity::Edges, weights, Access::WRITE)?;
    (&mut w)
        .result_in(SAME_OBJ)
        .scalar_multiplication(&scale)?
        .finish();
    assert_eq!(w.read_component(Flat(1))?, scalar!(Real, I16, 4)?);
    assert_eq!(
        g.attribute(Entity::Edges, phases, Access::READ)?
            .read_component(Canonical([2, 2]))?,
        phase
    );
    let next = Dataset::new([("graph", &g)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    let reborn = Snapshot::from_parts(next.parts())?.deserialize(Roots::ALL, Restore::READ)?;
    let g2 = reborn.get::<Graph<Mixed, Hyper>>("graph")?;
    assert_eq!(
        g2.attribute(Entity::Edges, weights, Access::READ)?
            .read_component(Flat(1))?,
        scalar!(Real, I16, 4)?
    );
    assert_eq!(
        g2.attribute(Entity::Edges, phases, Access::READ)?
            .read_component(Flat(1))?,
        phase
    );
    let frozen = snap.deserialize(Roots::Named(&["graph"]), Restore::READ)?;
    let graph = frozen.get::<Graph<Mixed, Hyper>>("graph")?;
    assert_eq!(
        graph
            .attribute(Entity::Edges, weights, Access::READ)?
            .read_component(Flat(1))?,
        scale
    );
    let mut missing = parts.clone();
    missing.regions.remove(info.attributes[0].2);
    assert_eq!(
        Snapshot::from_parts(missing).unwrap_err().category,
        Category::Integrity
    );
    let mut changed = parts;
    let mut bytes = changed.regions[info.attributes[1].2].bytes().to_vec();
    bytes[0] ^= 1;
    changed
        .regions
        .insert(info.attributes[1].2.into(), ImmutableRegion::new(bytes));
    assert_eq!(
        Snapshot::from_parts(changed).unwrap_err().category,
        Category::Integrity
    );
    Ok(())
}
