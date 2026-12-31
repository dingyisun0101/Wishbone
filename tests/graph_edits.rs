//! A structural change and its numerical consequences form one graph edit.
use wishbone::{Category, Result, graph::*, prelude::*, runtime::*, serialization::*};

#[test]
fn graph_changes_preserve_surviving_identities() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let vertices = IndexSet::new(["A", "B", "C"])?;
    let edges = IndexSet::new(["e1", "e2", "e3", "e4"])?;
    let a = vertices.index("A")?;
    let b = vertices.index("B")?;
    let c = vertices.index("C")?;
    let initial = [
        (edges.index("e1")?, a.clone(), b.clone()),
        (edges.index("e2")?, a.clone(), b.clone()),
        (edges.index("e3")?, b.clone(), b.clone()),
    ];
    let weight = AttributeKey::<Real, I8, 1>::new("weight")?;
    let weights = |r: &mut GraphRecords, values: Vec<Scalar<Real, I8>>| {
        let axis = Axis::new(
            values.len(),
            Some((&r.edges, r.edges.members().to_vec())),
            None,
        )?;
        r.set_attribute(Entity::Edges, weight, Tensor::new([axis], Values(values))?)
    };
    let original = |r: &mut GraphRecords| {
        weights(
            r,
            vec![
                scalar!(Real, I8, 2)?,
                scalar!(Real, I8, -2)?,
                scalar!(Real, I8, 0)?,
            ],
        )
    };
    let insert = |r: &mut GraphRecords| {
        r.insert_edge(Edge {
            index: edges.index("e4")?,
            endpoints: vec![
                (a.clone(), Endpoint::Tail),
                (b.clone(), Endpoint::Tail),
                (c.clone(), Endpoint::Head),
            ],
        })?;
        weights(
            r,
            vec![
                scalar!(Real, I8, 5)?,
                scalar!(Real, I8, -2)?,
                scalar!(Real, I8, 0)?,
                scalar!(Real, I8, 1)?,
            ],
        )
    };
    let mut binary = Graph::<Directed, Binary>::from_edges(vertices.clone(), initial.clone())?;
    binary.edit(original)?;
    let before = binary.records().incidences.clone();
    assert_eq!(
        binary.edit(insert).unwrap_err().category,
        Category::Constraint
    );
    assert_eq!(binary.records().incidences, before);
    assert_eq!(binary.records().edges.members().len(), 3);
    assert_eq!(
        binary
            .attribute(Entity::Edges, weight, Access::READ)?
            .read_component(Flat(1))?,
        scalar!(Real, I8, 2)?
    );
    let mut hyper = Graph::<Directed, Hyper>::from_edges(vertices.clone(), initial)?;
    hyper.edit(original)?;
    let before = hyper.records().incidences.clone();
    hyper.edit(insert)?;
    assert_eq!(&hyper.records().incidences[..6], &before);
    assert_eq!(hyper.records().incidences.len(), 9);
    assert_eq!(hyper.records().edges.members(), edges.members());
    assert_eq!(
        hyper
            .attribute(Entity::Edges, weight, Access::READ)?
            .read_component(Flat(1))?,
        scalar!(Real, I8, 5)?
    );
    assert!(hyper.edit(insert).is_err());

    // Even an empty occurrence set has one identity, including after restart.
    let mut empty = Graph::<Mixed, Hyper>::from_edges(vertices, Vec::<Edge>::new())?;
    let set = empty.records().set(Entity::Incidences)?;
    let field = AttributeKey::<Real, I8, 1>::new("endpoint")?;
    let axis = Axis::new(0, Some((&set, vec![])), None)?;
    empty.edit(|r| {
        r.set_attribute(
            Entity::Incidences,
            field,
            Tensor::new([axis], Fill(scalar!(Real, I8, 0)?))?,
        )
    })?;
    let snapshot = Dataset::new([("empty", &empty), ("set", &set)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?;
    let restored =
        Snapshot::from_parts(snapshot.parts())?.deserialize(Roots::ALL, Restore::READ)?;
    let empty = restored.get::<Graph<Mixed, Hyper>>("empty")?;
    assert_eq!(
        &empty.records().set(Entity::Incidences)?,
        restored.get::<IndexSet>("set")?
    );
    assert_eq!(
        empty
            .attribute(Entity::Incidences, field, Access::READ)?
            .describe()
            .shape,
        [0]
    );
    Ok(())
}
