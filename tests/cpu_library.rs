//! Borrow real and complex components directly. Ordered products must retain
//! Wishbone's original reduction order even after a library dispatch.
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn native_products_respect_policy_and_resource_limits() -> Result<()> {
    let workers = std::thread::available_parallelism().unwrap().get().min(3);
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .limit(CPU, threads(workers))
        .collect(TRACE)
        .start()?;
    let a = Axis::new(2, None, None)?;
    let i = scalar!(Complex, F64, 0.0, 1.0)?;
    let x = scalar!(Complex, F64, 1.0, 0.0)?;
    let y = scalar!(Complex, F64, 2.0, 0.0)?;
    let z = scalar!(Complex, F64, 0.0, 0.0)?;
    let m = Matrix::new(a.clone(), a, Values([x, i, z, y]), Property::GENERAL)?;
    let doubled = (&m)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&m, Pairing::ALIGNED)?
        .finish();
    assert!(rt.statistics().events().last().unwrap().faer);
    assert_eq!(doubled.read_component(Flat(1))?, x);
    assert_eq!(
        doubled.read_component(Flat(2))?,
        scalar!(Complex, F64, 0.0, 3.0)?
    );
    assert_eq!(doubled.read_component(Flat(3))?, z);
    assert_eq!(
        doubled.read_component(Flat(4))?,
        scalar!(Complex, F64, 4.0, 0.0)?
    );

    let width = 96;
    let axis = Axis::new(width, None, None)?;
    let unit = scalar!(Real, F32, 1.0)?;
    let b = Matrix::new(
        axis.clone(),
        axis,
        Values(vec![unit; width * width]),
        Property::GENERAL,
    )?;
    let before = rt.statistics();
    let out = (&b)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&b, Pairing::ALIGNED)?
        .finish();
    let delta = rt.statistics().since(&before)?;
    assert_eq!(
        delta.operations().map(|(_, _, _, r)| r.faer).sum::<u64>(),
        1
    );
    let event = delta.events().last().unwrap();
    assert!(event.faer && !event.blas && event.device.is_none());
    assert_eq!(event.parallel, workers > 1);
    assert!(event.workers <= workers);
    assert_eq!(
        out.read_component(Flat(width * width))?,
        scalar!(Real, F32, 96.0)?
    );
    rt.configure(RuntimeConfig {
        bitwise: true,
        ..rt.statistics().config()
    })?;
    let ordered = (&b)
        .result_in(NEW_OBJ)
        .matrix_multiplication(&b, Pairing::ALIGNED)?
        .finish();
    assert!(!rt.statistics().events().last().unwrap().faer);
    for p in [1, 35, width * width] {
        assert_eq!(
            ordered.read_component(Flat(p))?,
            out.read_component(Flat(p))?
        );
    }
    // A change in the summation order of the leading three terms
    // changes a zero to a one. Exercise fixed and dynamic row widths,
    // including a partial last work block and a scalar-sized row.
    macro_rules! verify_rows {
        ($dtype:ident) => {{
            let big = scalar!(Real, $dtype, 1.0e20)?;
            let small = scalar!(Real, $dtype, 1.0)?;
            let neg = scalar!(Real, $dtype, -1.0e20)?;
            let zero = scalar!(Real, $dtype, 0.0)?;
            for k in [1, 2, 3, 4, 5, 8, 9, 12, 16, 17, 129] {
                let rows = if k == 12 { 8195 } else { 19 };
                let axis = Axis::new(k, None, None)?;
                let mut data = vec![zero; rows * k];
                for (i, row) in data.chunks_exact_mut(k).enumerate() {
                    if k >= 3 && i % 2 == 0 {
                        row[..3].copy_from_slice(&[big, small, neg]);
                    } else {
                        row[k - 1] = small;
                    }
                }
                let matrix =
                    Tensor::new([Axis::new(rows, None, None)?, axis.clone()], Values(data))?;
                let column = Tensor::new([axis], Values(vec![small; k]))?;
                let result: Tensor<Real, $dtype, 1> = (&matrix)
                    .result_in(NEW_OBJ)
                    .tensor_contraction(&column, [(2, 1)])?
                    .finish();
                let last = rt.statistics().events().last().unwrap().clone();
                assert!(!last.faer);
                for i in 0..rows {
                    let expected = if k >= 3 && i % 2 == 0 { zero } else { small };
                    assert_eq!(result.read_component(Flat(i + 1))?, expected);
                }
            }
        }};
    }
    verify_rows!(F32);
    verify_rows!(F64);
    Ok(())
}
