//! Query accelerators must agree with a record scan after every valid edit.
use wishbone::{Reason, Result, graph::*, prelude::*, serialization::*};

fn compare(graph: &Graph<Directed, Binary>) -> Result<()> {
    let data = graph.records();
    for entity in data.vertices.members().iter().chain(data.edges.members()) {
        for role in [
            None,
            Some(Endpoint::Tail),
            Some(Endpoint::Head),
            Some(Endpoint::Undirected),
        ] {
            let expected = data
                .incidences
                .iter()
                .filter(|entry| {
                    (entry.vertex == *entity || entry.edge == *entity)
                        && role.is_none_or(|r| entry.role == r)
                })
                .collect::<Vec<_>>();
            let selected =
                graph.incidences(entity, role.map_or(RoleFilter::ALL, RoleFilter::role))?;
            assert_eq!(selected, expected);
        }
    }
    Ok(())
}

#[test]
fn indexed_vertices_and_edges_follow_transactional_changes() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let edges = IndexSet::new(0..81_i64)?;
    for count in [6, 700] {
        let vertices = IndexSet::new(0..count)?;
        let a = vertices.index(1)?;
        let b = vertices.index(2)?;
        let rows = edges.members()[..80].iter().enumerate().map(|(i, e)| {
            let from = if i % 3 == 0 { &a } else { &b };
            (e.clone(), from.clone(), b.clone())
        });
        let mut graph = Graph::<Directed, Binary>::from_edges(vertices.clone(), rows)?;
        compare(&graph)?;
        assert_eq!(graph.neighbors(&b, Traversal::INCOMING)?.len(), 80);
        let foreign = IndexSet::new([1])?.index(1)?;
        assert_eq!(
            graph
                .incidences(&foreign, RoleFilter::ALL)
                .unwrap_err()
                .reason,
            Reason::Missing
        );
        // Record order can change independently of endpoint positions.
        graph.edit(|records| {
            records.incidences.rotate_left(39);
            records.insert_edge((edges.index(80)?, a.clone(), a.clone()))
        })?;
        compare(&graph)?;
        let previous = graph.records().incidences.clone();
        assert!(
            graph
                .edit(|records| {
                    records.incidences[1].vertex = foreign;
                    Ok(())
                })
                .is_err()
        );
        assert_eq!(graph.records().incidences, previous);
        compare(&graph)?;
        let snapshot =
            Dataset::new([("g", &graph)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
        let checked = Snapshot::from_parts(snapshot.parts())?;
        let mut restored = checked.deserialize(Roots::ALL, Restore::WORKING)?;
        let restored = restored.take::<Graph<Directed, Binary>>("g")?;
        compare(&restored)?;
    }
    Ok(())
}
