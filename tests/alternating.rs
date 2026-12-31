//! Interleaved and separate coordinate planes must both support stable updates.
use wishbone::{Result, prelude::*, runtime::*};
#[test]
fn stable_working_set() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(2))
        .execute_on(CPU)
        .start()?;
    let one = scalar!(Real, F64, 1.)?;
    let zero = scalar!(Real, F64, 0.)?;
    let x = Axis::new(257, None, None)?;
    let y = Axis::new(3, None, None)?;
    for (axes, over) in [([x.clone(), y.clone()], 1), ([y, x], 2)] {
        let mut r = Tensor::new(axes.clone(), Values(vec![zero; 771]))?;
        let delta = Tensor::new(axes, Values(vec![one; 771]))?;
        let id = r.describe().storage.id;
        let step = |t: &mut Tensor<Real, F64, 2>| -> Result<Tensor<Real, F64, 1>> {
            (&mut *t)
                .result_in(SAME_OBJ)
                .componentwise_addition(&delta, Pairing::ALIGNED)?
                .finish();
            Ok((&*t)
                .result_in(NEW_OBJ)
                .reduce(Reduction::SUM, [over])?
                .finish())
        };
        step(&mut r)?;
        let baseline = rt.statistics();
        let baseline_memory = rt.memory_usage().0;
        for i in 2..=101 {
            let sums = step(&mut r)?;
            for k in 1..=3 {
                assert_eq!(
                    sums.read_component(Flat(k))?,
                    Scalar::__literal([f64::from(257 * i)])?
                );
            }
        }
        assert_eq!(r.describe().storage.id, id);
        assert_eq!(rt.memory_usage().0, baseline_memory);
        let change = rt.statistics().since(&baseline)?;
        for name in ["componentwise_addition", "reduce"] {
            let (_, _, _, record) = change
                .operations()
                .find(|(owner, op, _, _)| *owner == Some(id) && *op == name)
                .unwrap();
            assert_eq!(
                (record.calls, record.layout_changes, record.failures),
                (100, 0, 0)
            );
        }
    }
    Ok(())
}
