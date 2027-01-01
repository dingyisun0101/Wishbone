//! Compare every observed step against a separate whole-array spring solver.
mod reference;
use wishbone_physics::{
    ChainState,
    prelude::*,
    wishbone::{Result, runtime::Execution},
};

struct State {
    q: Vec<f64>,
    v: Vec<f64>,
}
fn q(x: f64) -> Scalar<Real, F64> {
    Scalar::__literal([x]).unwrap()
}

#[test]
fn open_chain_reference() -> Result<()> {
    Runtime::DEFAULT.start()?;
    for n in [1, 3, 257] {
        for c in [0.0, 0.375] {
            let mut y = State {
                q: (0..n).map(|i| f64::from(i % 9 - 4) / 16.).collect(),
                v: (0..n).map(|i| f64::from(i % 7 - 2) / 8.).collect(),
            };
            let axis = Axis::new(y.q.len(), None, Some("site"))?;
            let field = |data: &[f64]| {
                Tensor::new(
                    [axis.clone()],
                    Values(data.iter().copied().map(q).collect::<Vec<_>>()),
                )
            };
            let mut chain =
                ChainState::new(field(&y.q)?, field(&y.v)?, Mass::new(q(1.))?, q(0.), 0)?;
            let law = SpringChain {
                tether: Stiffness::new(q(1.))?,
                coupling: Stiffness::new(q(c))?,
                periodic: false,
            };
            for step in 0..=64 {
                assert_eq!(
                    chain.clock(),
                    (q(f64::from(step) / 32.), u64::try_from(step).unwrap())
                );
                assert_eq!(
                    chain.energy(law)?,
                    q(reference::energy(&y, c)),
                    "energy at {step}"
                );
                for (actual, expected) in [(chain.fields().0, &y.q), (chain.fields().1, &y.v)] {
                    for (i, &value) in expected.iter().enumerate() {
                        assert_eq!(
                            actual.read_component(Flat(i + 1))?,
                            q(value),
                            "step {step}, site {i}"
                        );
                    }
                }
                if step < 64 {
                    reference::step(&mut y, c, 1. / 32.);
                    chain = (&chain)
                        .result_in(NEW_OBJ)
                        .transition(|s| {
                            s.advance(
                                law,
                                TimeStep::new(q(1. / 32.))?,
                                Integrator::RungeKutta4,
                                Execution::Cpu,
                            )
                        })?
                        .finish();
                }
            }
        }
    }
    Ok(())
}
