use EndpointOrder::{ORDERED, UNORDERED};
use wishbone::{Category, Result, graph::*, prelude::*, runtime::*, serialization::*};

fn pair(v: &IndexSet, k: usize) -> [(Index, Endpoint); 2] {
    [k / 3, k % 3].map(|p| (v.members()[p].clone(), Endpoint::Undirected))
}

#[test]
fn endpoint_identity_and_transactional_edits() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let v = IndexSet::new(["A", "B", "C"])?;
    let ids = IndexSet::new(0_i64..27)?;
    let triples: Vec<_> = (0..27)
        .map(|k| Edge {
            index: ids.members()[k].clone(),
            endpoints: [k / 9, k / 3 % 3, k % 3]
                .map(|p| (v.members()[p].clone(), Endpoint::Undirected))
                .to_vec(),
        })
        .collect();
    let mut graph = Graph::<Undirected, Hyper>::from_edges(v.clone(), triples.clone())?;
    graph.edit(|r| {
        r.incidences.reverse();
        Ok(())
    })?;
    let mut classes = std::collections::HashSet::new();
    for e in &triples {
        assert_eq!(
            graph.edges_with_endpoints(&e.endpoints, ORDERED)?,
            std::slice::from_ref(&e.index)
        );
        let found = graph.edges_with_endpoints(&e.endpoints, UNORDERED)?;
        let [i, j, k] = [0, 1, 2].map(|p| &e.endpoints[p].0);
        let count = if i == j && j == k {
            1
        } else if i == j || j == k || i == k {
            3
        } else {
            6
        };
        assert_eq!(found.len(), count);
        classes.insert(found);
    }
    assert_eq!(classes.len(), 10);
    let failure = EndpointMap::new(graph, UNORDERED).unwrap_err();
    assert_eq!(failure.error.category, Category::Constraint);
    let ordered = EndpointMap::new(failure.input, ORDERED)?;
    assert_eq!(
        ordered.edge_at(&triples[7].endpoints)?,
        Some(triples[7].index.clone())
    );
    let mut batches = 0;
    let mut collisions = 0;
    let mut swaps = 0;
    for order in [ORDERED, UNORDERED] {
        let equal =
            |p: usize, q: usize| p == q || order == UNORDERED && p / 3 == q % 3 && p % 3 == q / 3;
        let empty = Graph::<Undirected, Binary>::from_edges(v.clone(), Vec::<Edge>::new())?;
        let map = EndpointMap::new(empty, order)?;
        assert!(map.edge_at(&[]).is_err());
        assert!(
            map.edge_at(&pair(&IndexSet::new(["A", "B", "C"])?, 1))
                .is_err()
        );
        let snap =
            Dataset::new([("map", &map)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
        let mut roots =
            Snapshot::from_parts(snap.parts())?.deserialize(Roots::ALL, Restore::WORKING)?;
        assert!(roots.get::<Graph<Undirected, Binary>>("map").is_err());
        let mut restored = roots.take::<EndpointMap<Undirected, Binary>>("map")?;
        assert_eq!(restored.order(), order);
        let vertices = restored.graph().records().vertices.clone();
        for (i, k) in [1, 3].into_iter().enumerate() {
            let result = restored.edit(|r| {
                r.insert_edge(Edge {
                    index: ids.members()[i].clone(),
                    endpoints: pair(&vertices, k).to_vec(),
                })
            });
            assert_eq!(result.is_ok(), order == ORDERED || i == 0);
        }
        assert_eq!(
            restored.edge_at(&pair(&vertices, 3))?,
            Some(ids.members()[usize::from(order == ORDERED)].clone())
        );
        for a in 0..9 {
            for b in 0..9 {
                if equal(a, b) {
                    continue;
                }
                let edges = [a, b].into_iter().enumerate().map(|(i, k)| Edge {
                    index: ids.members()[i].clone(),
                    endpoints: pair(&v, k).to_vec(),
                });
                let mut map = EndpointMap::new(
                    Graph::<Undirected, Binary>::from_edges(v.clone(), edges)?,
                    order,
                )?;
                let assign = |r: &mut GraphRecords, first, second| {
                    for (group, k) in r
                        .incidences
                        .as_chunks_mut::<2>()
                        .0
                        .iter_mut()
                        .zip([first, second])
                    {
                        for (i, (vertex, _)) in group.iter_mut().zip(pair(&v, k)) {
                            i.vertex = vertex;
                        }
                    }
                    Ok(())
                };
                for x in 0..9 {
                    for y in 0..9 {
                        batches += 1;
                        let result = map.edit(|r| assign(r, x, y));
                        let expected = if equal(x, y) {
                            collisions += 1;
                            assert_eq!(result.unwrap_err().category, Category::Constraint);
                            [a, b]
                        } else {
                            result?;
                            swaps += usize::from(x == b && y == a);
                            [x, y]
                        };
                        for (i, k) in expected.into_iter().enumerate() {
                            assert_eq!(map.edge_at(&pair(&v, k))?, Some(ids.members()[i].clone()));
                        }
                        if !equal(x, y) {
                            map.edit(|r| assign(r, a, b))?;
                        }
                    }
                }
            }
        }
    }
    assert_eq!((batches, collisions, swaps), (11178, 1638, 138));
    Ok(())
}
