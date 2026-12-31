//! Long reductions use fixed partitions in component order.
use wishbone::{Reason, Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;
#[test]
fn long_norms() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .collect(TRACE)
        .bitwise(true)
        .start()?;
    let n = 65_539;
    let shape = || Axis::new(n, None, None);
    let z = scalar!(Real, F64, 0.0)?;
    let a = scalar!(Real, F64, 3.0)?;
    let b = scalar!(Real, F64, 4.0)?;
    let tiny = scalar!(Real,F64,bits 1)?;
    let big = scalar!(Real,F64,bits 0x7fefffffffffffff)?;
    let inf = scalar!(Real,F64,bits 0x7ff0000000000000)?;
    let nan = scalar!(Real,F64,bits 0x7ff8000000000001)?;
    let items: Vec<_> = [a, b, z, tiny].into_iter().cycle().take(n).collect();
    let x = Tensor::new([shape()?], Values(items.clone()))?;
    let interleaved = Tensor::new(
        [shape()?, Axis::new(2, None, None)?],
        Values(items.iter().flat_map(|&x| [x, big]).collect::<Vec<_>>()),
    )?;
    let y: View<_, _, 1> = interleaved.borrow_slice(
        Selection([AxisSelection::ALL, AxisSelection::fix(1)]),
        Access::READ,
    )?;
    let mut bits = None;
    for workers in [1, 4, 2] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        let (norm, view, unit) = pool.install(|| -> Result<_> {
            Ok((
                (&x).result_in(NEW_OBJ).frobenius_norm()?.finish(),
                (&y).result_in(NEW_OBJ).frobenius_norm()?.finish(),
                (&x).result_in(NEW_OBJ).frobenius_normalization()?.finish(),
            ))
        })?;
        let event = rt.statistics().events().last().unwrap().clone();
        assert!(event.faer);
        assert_eq!(event.parallel, workers > 1);
        let size = f64::from_ne_bytes(norm.as_bytes().try_into().unwrap());
        assert!((size - ((n.div_ceil(4) * 25) as f64).sqrt()).abs() < 1.0e-10);
        assert_eq!(norm.as_bytes(), view.as_bytes());
        let first = unit.read_component(Flat(1))?;
        assert_eq!(
            f64::from_ne_bytes(first.as_bytes().try_into().unwrap()),
            3. / size
        );
        let result = (size.to_bits(), first.as_bytes().to_vec());
        assert_eq!(bits.get_or_insert(result.clone()), &result);
    }
    for (first, last, expected) in [
        (big, z, big),
        (tiny, z, tiny),
        (tiny, tiny, tiny),
        (nan, inf, inf),
        (big, big, inf),
    ] {
        let mut data = vec![z; n];
        data[0] = first;
        data[n - 1] = last;
        let mut t = Tensor::new([shape()?], Values(data))?;
        assert_eq!((&t).result_in(NEW_OBJ).frobenius_norm()?.finish(), expected);
        if expected == inf {
            let failure = (&mut t)
                .result_in(SAME_OBJ)
                .frobenius_normalization()
                .unwrap_err();
            assert_eq!(failure.reason, Reason::OutOfRange);
            assert_eq!(t.read_component(Flat(1))?.as_bytes(), first.as_bytes());
        }
    }
    let c = scalar!(Complex, F32, 3.0, 4.0)?;
    let family: Family<Vector<Complex, F32>> =
        Family::new(Axis::new(3, None, None)?, shape()?, Values(vec![c; 3 * n]))?;
    let lengths: Family<Scalar<Real, F32>, 1> =
        (&family).result_in(NEW_OBJ).memberwise_l2_norm()?.finish();
    for i in 1..=3 {
        let r = lengths.read_component(Flat(i))?;
        let actual = f32::from_ne_bytes(r.as_bytes().try_into().unwrap());
        assert!((actual - 5. * (n as f32).sqrt()).abs() < 0.002);
    }
    Ok(())
}
