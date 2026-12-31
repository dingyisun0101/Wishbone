use super::*;
use std::ops::Bound::{Excluded, Included};
use wishbone::{
    geometry::*,
    graph::{
        projection::{Adjacency, AdjacencyAxes, LoopCount, Loss, Projection},
        *,
    },
};

type G = Graph<Directed, Binary>;
type Field = Family<S, 1>;

fn labelled(set: &IndexSet) -> Result<Axis> {
    Axis::new(
        set.members().len(),
        Some((set, set.members().to_vec())),
        None,
    )
}

fn projection() -> Projection {
    Projection::new(
        AdjacencyAxes::SOURCE_ROWS,
        LoopCount::ONCE,
        [
            Loss::Identities,
            Loss::Multiplicity,
            Loss::Weights,
            Loss::Attributes,
            Loss::Connectivity,
        ],
    )
}

pub fn check() {
    let vertices = IndexSet::new(["a", "b"]).unwrap();
    let edges = IndexSet::new(["ab"]).unwrap();
    let a = vertices.index("a").unwrap();
    let b = vertices.index("b").unwrap();
    let e = edges.index("ab").unwrap();
    let edge = || (e.clone(), a.clone(), b.clone());
    let build = || G::from_edges(vertices.clone(), [edge()]);
    let endpoints = [(a.clone(), Endpoint::Tail), (b.clone(), Endpoint::Head)];
    case!(
        concat!(
            "Graph.new Graph.from_edges Graph.records Graph.incidences Graph.neighbors ",
            "Graph.edges_with_endpoints GraphRecords.new GraphRecords.set GraphRecords.insert_edge ",
            "RoleFilter.ALL RoleFilter.role Direction.allows Arity.BINARY",
        ),
        {
            assert!(black_box(Binary::BINARY));
            assert!(Directed::allows(true) && !Directed::allows(false));
            let mut records =
                GraphRecords::new(vertices.clone(), IndexSet::new(Vec::<i64>::new())?, vec![]);
            records.insert_edge(edge())?;
            assert_eq!(records.set(Entity::Edges)?.members(), edges.members());
            let g = G::new(records, Interpretation::RECORDS)?;
            assert_eq!(
                g.records().edges.members(),
                build()?.records().edges.members()
            );
            assert_eq!(g.incidences(&e, RoleFilter::ALL)?.len(), 2);
            assert_eq!(g.incidences(&a, RoleFilter::role(Endpoint::Tail))?.len(), 1);
            assert_eq!(g.neighbors(&a, Traversal::OUTGOING)?.len(), 1);
            assert_eq!(
                g.edges_with_endpoints(&endpoints, EndpointOrder::ORDERED)?,
                std::slice::from_ref(&e)
            );
        }
    );
    case!(
        "EndpointMap.new EndpointMap.graph EndpointMap.order EndpointMap.edge_at EndpointMap.edit",
        {
            let mut map = EndpointMap::new(build()?, EndpointOrder::ORDERED).unwrap();
            assert_eq!(map.order(), EndpointOrder::ORDERED);
            assert_eq!(map.graph().records().edges.members(), edges.members());
            map.edit(|r| {
                r.incidences.reverse();
                Ok(())
            })?;
            assert_eq!(map.edge_at(&endpoints)?, Some(e.clone()));
        }
    );
    case!(
        concat!(
            "Graph.edit Graph.describe GraphRecords.set_attribute AttributeKey.new ",
            "AttributeAccess.attribute Adjacency.weight Projection.new",
        ),
        {
            let mut g = build()?;
            let key = AttributeKey::<Real, F64, 1>::new("w")?;
            g.edit(|r| {
                r.set_attribute(
                    Entity::Edges,
                    key,
                    Tensor::new([labelled(&r.edges)?], Fill(real!(2.)))?,
                )
            })?;
            assert_eq!(g.describe().count(), 1);
            assert_eq!(
                g.attribute(Entity::Edges, key, Access::READ)?
                    .read_component(Flat(1))?,
                real!(2.)
            );
            let p = (&g)
                .result_in(NEW_OBJ)
                .represent(Adjacency::weight(key, Reduction::SUM), projection())?
                .finish();
            assert_eq!(p.matrix.read_component(ByIndex([&a, &b]))?, real!(2.));
        }
    );
    case!(
        "ctor.Occurrences ctor.Endpoints ctor.Directed ctor.Binary ctor.Undirected ctor.Mixed ctor.Hyper",
        {
            let g = build()?;
            let e = (&g)
                .result_in(NEW_OBJ)
                .represent(projection::Endpoints, Fidelity::LOSSLESS)?
                .finish();
            let restored = G::new(e, Interpretation::ENDPOINTS)?;
            let r = (&restored)
                .result_in(NEW_OBJ)
                .represent(Occurrences, Fidelity::LOSSLESS)?
                .finish();
            let again = G::new(r, Interpretation::OCCURRENCES)?;
            assert_eq!(again.records().incidences, g.records().incidences);
            assert!(Undirected::allows(false) && !Undirected::allows(true));
            assert!(Mixed::allows(true) && Mixed::allows(false));
            let mixed = Graph::<Mixed, Hyper>::from_edges(vertices.clone(), Vec::<Edge>::new())?;
            assert!(mixed.records().incidences.is_empty());
        }
    );
    case!(
        concat!(
            "Graph.new.represent GraphForm.encode GraphInput.records Incidence.SIGNED Incidence.COUNTS ",
            "Incidence.MEMBERSHIP Fidelity.LOSSLESS",
        ),
        {
            let g = build()?;
            let s = Incidence::SIGNED.encode(&g, Fidelity::LOSSLESS)?.finish();
            assert_eq!(
                s.matrix.read_component(ByIndex([&a, &e]))?,
                scalar!(Real, I64, -1)?
            );
            let r = GraphInput::<Directed, Binary>::records(s, Interpretation::INCIDENCE)?;
            assert_eq!(r.incidences, g.records().incidences);
            let m = (&g)
                .result_in(NEW_OBJ)
                .represent(Incidence::MEMBERSHIP, Fidelity::LOSSLESS)?
                .finish();
            let c = (&g)
                .result_in(NEW_OBJ)
                .represent(Incidence::COUNTS, Fidelity::LOSSLESS)?
                .finish();
            assert_eq!(
                m.matrix.read_component(ByIndex([&b, &e]))?,
                scalar!(Real, U8, 1)?
            );
            assert_eq!(
                c.matrix.read_component(ByIndex([&b, &e]))?,
                scalar!(Real, U64, 1)?
            );
        }
    );
    case!(
        concat!(
            "Adjacency.PRESENCE Adjacency.MULTIPLICITY ctor.Adjacency Interpretation.MULTIPLICITY ",
            "graph.projection.EdgeIds.Ordered",
        ),
        {
            let g = build()?;
            let m = (&g)
                .result_in(NEW_OBJ)
                .represent(Adjacency::PRESENCE, projection())?
                .finish();
            assert_eq!(
                m.matrix.read_component(ByIndex([&a, &b]))?,
                scalar!(Real, U8, 1)?
            );
            let c = (&g)
                .result_in(NEW_OBJ)
                .represent(Adjacency::MULTIPLICITY, projection())?
                .finish();
            let h = G::new(
                &c.matrix,
                Interpretation::MULTIPLICITY(
                    AdjacencyAxes::SOURCE_ROWS,
                    LoopCount::ONCE,
                    projection::EdgeIds::Ordered(edges.clone()),
                ),
            )?;
            assert_eq!(h.records().edges.members(), edges.members());
        }
    );
    case!(
        concat!(
            "Family.new.unordered_pairs_by_distance UnorderedPairs.describe UnorderedPairs.neighbors ",
            "Interpretation.UNORDERED_PAIRS VertexIds.ByPosition graph.EdgeIds.Ordered",
        ),
        {
            let points = F::new(
                Axis::new(2, None, None)?,
                Axis::new(1, None, None)?,
                Values([real!(0.), real!(1.)]),
            )?;
            let pairs = (&points)
                .result_in(NEW_OBJ)
                .unordered_pairs_by_distance(
                    Distance::EUCLIDEAN,
                    Excluded(&real!(0.)),
                    Included(&real!(1.)),
                )?
                .finish();
            assert_eq!(pairs.describe().count, 1);
            assert_eq!(pairs.neighbors(Position(1))?.count(), 1);
            let g = Graph::<Undirected, Binary>::new(
                &pairs,
                Interpretation::UNORDERED_PAIRS(
                    VertexIds::ByPosition(vertices.clone()),
                    EdgeIds::Ordered(edges.clone()),
                ),
            )?;
            assert_eq!(g.records().incidences.len(), 2);
        }
    );
    case!(
        concat!(
            "Graph.new.map_edges Family.slot.ordered_neighborhood_reduction Visit.endpoint_value ",
            "Visit.receiver_value Visit.neighbor_value Visit.edge_value ",
            "Visit.receiver_endpoint_position Side.equal Term.is_finite Predicate.choose ",
            "Term.scalar_addition Term.scalar_subtraction Term.scalar_division ",
            "Term.scalar_multiplication",
        ),
        {
            let g = build()?;
            let values = Field::new(labelled(&vertices)?, [], Values([real!(3.), real!(1.)]))?;
            let weights = Field::new(labelled(&edges)?, [], Fill(real!(4.)))?;
            let terms: Field = (&g)
                .result_in(NEW_OBJ)
                .map_edges(|v| {
                    let left = v.endpoint_value(Position(1), &values);
                    let right = v.endpoint_value(Position(2), &values);
                    left.scalar_subtraction(right)
                        .scalar_multiplication(v.edge_value(&weights))
                        .scalar_division(&real!(2.))
                })?
                .finish();
            assert_eq!(terms.read_component(Flat(1))?, real!(4.));
            let result = (&values)
                .result_in(NEW_OBJ)
                .ordered_neighborhood_reduction((&g, Traversal::EITHER), |sum, v| {
                    let t = v.edge_value(&terms);
                    let next = v
                        .receiver_endpoint_position()
                        .equal(&Position(1))
                        .choose(sum.scalar_addition(&t), sum.scalar_subtraction(&t));
                    v.receiver_value(&values)
                        .is_finite()
                        .choose(next, v.neighbor_value(&values))
                })?
                .finish();
            assert_eq!(result.read_component(Flat(1))?, real!(7.));
        }
    );
    case!(
        "Term.componentwise_addition Term.componentwise_subtraction",
        {
            let g = build()?;
            let v = F::new(labelled(&vertices)?, axis(), Fill(real!(2.)))?;
            let result = (&v)
                .result_in(NEW_OBJ)
                .ordered_neighborhood_reduction((&g, Traversal::EITHER), |s, visit| {
                    let neighbor = visit.neighbor_value(&v);
                    s.componentwise_addition(&neighbor, P)
                        .componentwise_subtraction(neighbor, P)
                })?
                .finish();
            assert_eq!(result.read_component(Flat(2))?, real!(2.));
        }
    );
}
