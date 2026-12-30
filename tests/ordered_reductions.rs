//! The logical partition must survive changes to layout, workers and scratch space.
use wishbone::prelude::*;
use zerocopy::IntoBytes;

#[test]
fn fixed_partitions() -> Result<()> {
    let rt = Runtime::DEFAULT.bitwise(true).collect(TRACE).start()?;
    let n = 131_075;
    let z = scalar!(Real, F32, -0.0)?;
    let p = scalar!(Real, F32, 0.1)?;
    let q = scalar!(Real, F32, 1.5)?;
    let r = scalar!(Real, F32, -0.25)?;
    let v = Axis::new(n, None, None)?;
    let x = Vector::new(v.clone(), Values(vec![p; n]))?;
    let values: Vec<_> = [p, q, r, z].into_iter().cycle().take(n).collect();
    let y = Vector::new(v.clone(), Values(values.clone()))?;
    let reverse = Vector::new(
        v.clone(),
        Values(values.iter().copied().rev().collect::<Vec<_>>()),
    )?;
    let interleaved = Tensor::new(
        [v, Axis::new(2, None, None)?],
        Values(values.iter().flat_map(|&x| [x, z]).collect::<Vec<_>>()),
    )?;
    let col: View<_, _, 1> = interleaved.select(
        Selection([AxisSelection::ALL, AxisSelection::fix(1)]),
        Access::READ,
    )?;
    let column = Vector::borrow(col, [Role::COMPONENT])?;
    let expected: f64 = values
        .iter()
        .map(|v| {
            f64::from(0.1f32) * f64::from(f32::from_ne_bytes(v.as_bytes().try_into().unwrap()))
        })
        .sum();
    let mut reference = None;
    let config = rt.statistics().config();
    let (live, _) = rt.memory_usage();
    for (workers, tight) in [(1, false), (4, false), (2, false), (4, true)] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        rt.configure(if tight {
            config.limit(RAM, bytes(live + 8))
        } else {
            config
        })?;
        let (a, b, c) = pool.install(|| -> Result<_> {
            let inner = InnerProduct::EUCLIDEAN;
            let a = (&x)
                .result_in(NEW_OBJ)
                .inner_product(&y, ALIGNED, inner)?
                .finish();
            let b = (&x)
                .result_in(NEW_OBJ)
                .inner_product(&column, ALIGNED, inner)?
                .finish();
            let map = Pairing::correspondence(vec![(1, (1..=n).rev().collect())]);
            let c = (&x)
                .result_in(NEW_OBJ)
                .inner_product(&reverse, map, inner)?
                .finish();
            Ok((a, b, c))
        })?;
        let event = rt.statistics().events().last().unwrap().clone();
        assert_eq!(event.parallel, workers > 1 && !tight);
        assert_eq!(a.as_bytes(), b.as_bytes());
        assert_eq!(a.as_bytes(), c.as_bytes());
        let actual = f32::from_ne_bytes(a.as_bytes().try_into().unwrap());
        assert!((f64::from(actual) / expected - 1.).abs() < 1.0e-5);
        assert_eq!(actual.to_bits(), *reference.get_or_insert(actual.to_bits()));
    }
    Ok(())
}
