//! Reductions preserve canonical comparisons, even when a view needs gathering.
use wishbone::{Reason, Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

#[test]
fn ties_unordered_terms_and_grouped_products() -> Result<()> {
    let runtime = Runtime::DEFAULT
        .log_from(NORMAL)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    let config = runtime.statistics().config();
    let n = 65_539;
    let axis = Axis::new(n, None, None)?;
    let inf = scalar!(Real,F64,bits 0x7ff0000000000000)?;
    let neg_inf = scalar!(Real,F64,bits 0xfff0000000000000)?;
    let pos = scalar!(Real, F64, 0.0)?;
    let neg = scalar!(Real, F64, -0.0)?;
    for (op, filler) in [(Reduction::MINIMUM, inf), (Reduction::MAXIMUM, neg_inf)] {
        let mut data = vec![filler; n];
        data[125] = neg;
        data[128] = pos;
        data[4096] = pos;
        let x = Tensor::new([axis.clone()], Values(data))?;
        let out = (&x)
            .result_in(NEW_OBJ)
            .reduce::<Scalar<_, _>>(op, [1])?
            .finish();
        assert_eq!(neg.as_bytes(), out.as_bytes());
        assert!(runtime.statistics().events().last().unwrap().simd);
    }
    let nan = scalar!(Real,F64,bits 0x7ff8000000000001)?;
    for (first, failure) in [(0, 1), (12, 12), (4096, 4096), (n - 1, n - 1)] {
        let mut data = vec![pos; 2 * n];
        data[2 * first + 1] = nan;
        data[2 * n - 1] = nan;
        let x = Tensor::new([axis.clone(), Axis::new(2, None, None)?], Values(data))?;
        let view: View<_, _, 1> = x.borrow_slice(
            Selection([AxisSelection::ALL, AxisSelection::fix(2)]),
            Access::READ,
        )?;
        for op in [Reduction::MINIMUM, Reduction::MAXIMUM] {
            let error = (&view)
                .result_in(NEW_OBJ)
                .reduce::<Scalar<_, _>>(op, [1])
                .unwrap_err();
            assert_eq!(error.coordinate, [failure + 1]);
            assert_eq!(error.owner_coordinate, [failure + 1, 2]);
            assert_eq!(error.reason, Reason::NoKernel);
        }
    }

    let a = scalar!(Real, F32, 1.00001)?;
    let b = scalar!(Real, F32, 0.99999)?;
    let x = Tensor::new(
        [axis.clone()],
        Values([a, b].into_iter().cycle().take(n).collect::<Vec<_>>()),
    )?;
    let padded = Tensor::new(
        [axis, Axis::new(2, None, None)?],
        Values(
            [a, a, b, a]
                .into_iter()
                .cycle()
                .take(2 * n)
                .collect::<Vec<_>>(),
        ),
    )?;
    let view: View<_, _, 1> = padded.borrow_slice(
        Selection([AxisSelection::ALL, AxisSelection::fix(1)]),
        Access::READ,
    )?;
    let mut baseline = None;
    let live = runtime.memory_usage().0;
    for (workers, tight) in [(1, false), (2, false), (4, false), (4, true)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        runtime.configure(if tight {
            config.limit(RAM, bytes(live + 4))
        } else {
            config
        })?;
        let (direct, strided) = pool.install(|| -> Result<_> {
            let op = Reduction::PRODUCT;
            Ok((
                (&x).result_in(NEW_OBJ)
                    .reduce::<Scalar<_, _>>(op, [1])?
                    .finish(),
                (&view)
                    .result_in(NEW_OBJ)
                    .reduce::<Scalar<_, _>>(op, [1])?
                    .finish(),
            ))
        })?;
        let event = runtime.statistics().events().last().unwrap().clone();
        assert_eq!(event.parallel, workers > 1 && !tight);
        let actual = f32::from_ne_bytes(direct.as_bytes().try_into().unwrap());
        assert!((actual - 1.0).abs() < 0.001);
        assert_eq!(actual.to_bits(), *baseline.get_or_insert(actual.to_bits()));
        assert_eq!(direct.as_bytes(), strided.as_bytes());
    }
    Ok(())
}
