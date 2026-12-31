//! A fixed grouping across worker counts also applies to complex components.
use wishbone::{Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

#[test]
fn complex_sum_and_product() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    let config = rt.statistics().config();
    macro_rules! compare {
        ($dtype:ident, $f:ty, $sum_tol:expr, $product_tol:expr) => {{
            let n = 131_075;
            let row = Axis::new(n, None, None)?;
            let col = Axis::new(2, None, None)?;
            let a = scalar!(Complex, $dtype, 0.6, 0.8)?;
            let b = scalar!(Complex, $dtype, 0.6, -0.8)?;
            let z = scalar!(Complex, $dtype, 0.0, 0.0)?;
            let data = [a, b].into_iter().cycle().take(n).collect::<Vec<_>>();
            let padded = Tensor::new(
                [row.clone(), col],
                Values(data.iter().flat_map(|&x| [z, x]).collect::<Vec<_>>()),
            )?;
            let strided: View<_, _, 1> = padded.borrow_slice(
                Selection([AxisSelection::ALL, AxisSelection::fix(2)]),
                Access::READ,
            )?;
            let dense = Tensor::new([row], Values(data))?;
            let (live, _) = rt.memory_usage();
            for op in [Reduction::SUM, Reduction::PRODUCT] {
                let mut reference = None;
                for (threads, tight) in [(1, false), (4, false), (8, false), (4, true)] {
                    rt.configure(if tight {
                        config.limit(RAM, bytes(live + 16))
                    } else {
                        config
                    })?;
                    let team = rayon::ThreadPoolBuilder::new()
                        .num_threads(threads)
                        .build()
                        .unwrap();
                    let (x, y) = team.install(|| -> Result<_> {
                        Ok((
                            (&dense)
                                .result_in(NEW_OBJ)
                                .reduce::<Scalar<_, _>>(op, [1])?
                                .finish(),
                            (&strided)
                                .result_in(NEW_OBJ)
                                .reduce::<Scalar<_, _>>(op, [1])?
                                .finish(),
                        ))
                    })?;
                    let event = rt.statistics().events().last().unwrap().clone();
                    assert_eq!(event.parallel, threads > 1 && !tight);
                    assert_eq!(x.as_bytes(), y.as_bytes());
                    assert_eq!(
                        x.as_bytes(),
                        reference
                            .get_or_insert_with(|| x.as_bytes().to_vec())
                            .as_slice()
                    );
                    let [re, im]: [$f; 2] = bytemuck::pod_read_unaligned(x.as_bytes());
                    // Each pair has a sum of 1.2 and product of one in
                    // exact arithmetic. There is one unpaired entry.
                    if op == Reduction::SUM {
                        assert!((re / (n as $f * 0.6) - 1.).abs() < $sum_tol);
                        assert!((im - 0.8).abs() < $sum_tol);
                    } else {
                        assert!((re - 0.6).abs() < $product_tol);
                        assert!((im - 0.8).abs() < $product_tol);
                    }
                }
                rt.configure(config)?;
            }
        }};
    }
    compare!(F32, f32, 2e-5, 0.01);
    compare!(F64, f64, 1e-12, 1e-10);
    Ok(())
}
