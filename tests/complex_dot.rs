//! Conjugation, index pairing and scheduling must survive library dispatch.
use wishbone::{Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

#[test]
fn conjugated_vectors() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    let config = rt.statistics().config();
    macro_rules! verify {
        ($dtype:ident, $f:ty, $tolerance:expr) => {{
            let n = 131_075;
            let axis = Axis::new(n, None, None)?;
            let x = scalar!(Complex, $dtype, 0.1, -1.5)?;
            let a = scalar!(Complex, $dtype, 0.25, 0.5)?;
            let b = scalar!(Complex, $dtype, 1.0, -2.0)?;
            let data = [a, b].into_iter().cycle().take(n).collect::<Vec<_>>();
            let lhs = Vector::new(axis.clone(), Values(vec![x; n]))?;
            let rhs = Vector::new(axis.clone(), Values(data.clone()))?;
            let paired = Tensor::new(
                [axis, Axis::new(2, None, None)?],
                Values(data.iter().flat_map(|&y| [x, y]).collect::<Vec<_>>()),
            )?;
            let column = |j| {
                let v: View<_, _, 1> = paired.borrow_slice(
                    Selection([AxisSelection::ALL, AxisSelection::fix(j)]),
                    Access::READ,
                )?;
                Vector::borrow(v, [Role::COMPONENT])
            };
            let u = column(1)?;
            let v = column(2)?;
            let (live, _) = rt.memory_usage();
            for (side, sign) in [(InnerProduct::LEFT, 1.), (InnerProduct::RIGHT, -1.)] {
                let mut reference = None;
                for (threads, tight) in [(1, false), (4, false), (8, false), (4, true)] {
                    rt.configure(if tight {
                        config.limit(RAM, bytes(live))
                    } else {
                        config
                    })?;
                    let pool = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let (dense, strided) = pool.install(|| -> Result<_> {
                        Ok((
                            (&lhs)
                                .result_in(NEW_OBJ)
                                .inner_product(&rhs, Pairing::ALIGNED, side)?
                                .finish(),
                            (&u).result_in(NEW_OBJ)
                                .inner_product(&v, Pairing::ALIGNED, side)?
                                .finish(),
                        ))
                    })?;
                    let event = rt.statistics().events().last().unwrap().clone();
                    assert!(event.faer);
                    assert_eq!(event.parallel, threads > 1 && !tight);
                    assert_eq!(dense.as_bytes(), strided.as_bytes());
                    assert_eq!(
                        dense.as_bytes(),
                        reference
                            .get_or_insert_with(|| dense.as_bytes().to_vec())
                            .as_slice()
                    );
                    let [re, im]: [$f; 2] = bytemuck::pod_read_unaligned(dense.as_bytes());
                    // Sum the entries analytically, then apply the conjugation.
                    let yr = 65538. * 0.25 + 65537.;
                    let yi = 65538. * 0.5 - 65537. * 2.;
                    let xr = (0.1 as $f) as f64;
                    assert!((re as f64 / (xr * yr - 1.5 * yi) - 1.).abs() < $tolerance);
                    assert!((im as f64 / (sign * (xr * yi + 1.5 * yr)) - 1.).abs() < $tolerance);
                }
                rt.configure(config)?;
            }
            let set = IndexSet::new(0..257)?;
            let labels = set.members().to_vec();
            let rev = labels.iter().rev().cloned().collect();
            let axis = Axis::new(257, Some((&set, labels)), Some("site"))?;
            let reverse = Axis::new(257, Some((&set, rev)), Some("site"))?;
            let lhs = Vector::new(axis.clone(), Values(data[..257].to_vec()))?;
            let ys = [a, x, b].into_iter().cycle().take(257).collect::<Vec<_>>();
            let rhs = Vector::new(axis, Values(ys.clone()))?;
            let reordered = Vector::new(reverse, Values(ys.into_iter().rev().collect::<Vec<_>>()))?;
            let expected = (&lhs)
                .result_in(NEW_OBJ)
                .inner_product(&rhs, Pairing::ALIGNED, InnerProduct::RIGHT)?
                .finish();
            let actual = (&lhs)
                .result_in(NEW_OBJ)
                .inner_product(&reordered, Pairing::ALIGNED, InnerProduct::RIGHT)?
                .finish();
            assert_eq!(actual.as_bytes(), expected.as_bytes());
        }};
    }
    verify!(F32, f32, 2e-5);
    verify!(F64, f64, 1e-13);
    Ok(())
}
