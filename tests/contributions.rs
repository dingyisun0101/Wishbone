//! Exhaust the published three-vertex panel, including cancellation and signed zero.
use wishbone::{Result, graph::*, prelude::*, runtime::*};
use zerocopy::IntoBytes;

type Field = Family<Scalar<Real, F32>, 1>;
fn field<const N: usize>(set: &IndexSet, entries: [f32; N]) -> Result<Field> {
    Family::new(
        Axis::new(N, Some((set, set.members().to_vec())), None)?,
        [],
        Values(entries.map(|v| Scalar::<Real, F32>::__literal([v]).unwrap())),
    )
}

#[test]
fn inline_and_prepared_terms_follow_serial_order() -> Result<()> {
    Runtime::DEFAULT.execute_on(CPU).bitwise(true).start()?;
    let nodes = IndexSet::new(0..3)?;
    let edges = IndexSet::new(0..2)?;
    let big = 16_777_216_f32;
    let totals = [big, 0., -0.];
    let weights = [0.5, 2., 1.];
    let initial = field(&nodes, totals)?;
    let weight = field(&nodes, weights)?;
    let masks = (0..8)
        .map(|m| {
            field(
                &nodes,
                std::array::from_fn::<_, 3, _>(|i| if m & (1 << i) != 0 { 1. } else { f32::NAN }),
            )
        })
        .collect::<Result<Vec<_>>>()?;
    let mut cases = 0;
    for k in 0usize..81 {
        let pair = [(k % 3, k / 3 % 3), (k / 9 % 3, k / 27)];
        let graph = Graph::<Undirected, Binary>::from_edges(
            nodes.clone(),
            pair.iter().enumerate().map(|(p, &(a, b))| Edge {
                index: edges.members()[p].clone(),
                endpoints: [a, b]
                    .map(|i| (nodes.members()[i].clone(), Endpoint::Undirected))
                    .to_vec(),
            }),
        )?;
        for x in [[4., 1., -2.], [big, 1., -1.], [0.1, -0.75, 17.5]] {
            let values = field(&nodes, x)?;
            for coeff in [[-0.5, -0.5], [-0.5, 2.], [2., -0.5], [2., 2.]] {
                let c = field(&edges, coeff)?;
                let terms: Field = (&graph)
                    .result_in(NEW_OBJ)
                    .map_edges(|p| {
                        p.endpoint_value(Position(1), &values)
                            .scalar_subtraction(p.endpoint_value(Position(2), &values))
                            .scalar_multiplication(p.edge_value(&c))
                    })?
                    .finish();
                for (mask, enabled) in masks.iter().enumerate() {
                    let mut expected = totals;
                    for (i, (a, b)) in pair.into_iter().enumerate() {
                        let y = (x[a] - x[b]) * coeff[i];
                        if mask & (1 << a) != 0 {
                            expected[a] += y * weights[a];
                        }
                        if mask & (1 << b) != 0 {
                            expected[b] -= y * weights[b];
                        }
                    }
                    for prepared in [false, true] {
                        let result = (&initial)
                            .result_in(NEW_OBJ)
                            .ordered_neighborhood_reduction((&graph, Traversal::EITHER), |s, v| {
                                let term = if prepared {
                                    v.edge_value(&terms)
                                } else {
                                    v.endpoint_value(Position(1), &values)
                                        .scalar_subtraction(v.endpoint_value(Position(2), &values))
                                        .scalar_multiplication(v.edge_value(&c))
                                };
                                let amount = term.scalar_multiplication(v.receiver_value(&weight));
                                let next =
                                    v.receiver_endpoint_position().equal(&Position(1)).choose(
                                        s.scalar_addition(&amount),
                                        s.scalar_subtraction(&amount),
                                    );
                                v.receiver_value(enabled).is_finite().choose(next, s)
                            })?
                            .finish();
                        for (i, value) in expected.iter().enumerate() {
                            assert_eq!(
                                result.read_component(Flat(i + 1))?.as_bytes(),
                                value.to_ne_bytes(),
                                "case {cases} prepared={prepared} component={i}"
                            );
                        }
                    }
                    cases += 1;
                }
            }
        }
    }
    assert_eq!(cases, 7776);
    Ok(())
}
