//! The caller specifies update order, exclusions, arithmetic and commit points.
use wishbone::{Result, prelude::*, random::*, runtime::*, serialization::*};

fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}

fn sample_positions() -> Result<()> {
    // This fixture fixes the caller's subdivision convention.
    let position = |n: u64, m: u64, j: u64| {
        assert!((1..=n).contains(&m) && (1..=m).contains(&j));
        1 + u64::try_from(u128::from(j - 1) * u128::from(n) / u128::from(m)).unwrap()
    };
    assert_eq!(position((1 << 53) + 1, 3, 2), 3_002_399_751_580_332);
    let real = |v| Scalar::<Real, I32>::__literal([v]).unwrap();
    let source = Tensor::new(
        [axis(5)?, axis(2)?],
        Values((1..=10).map(real).collect::<Vec<_>>()),
    )?;
    for (m, expected) in [
        (1, vec![1, 2]),
        (3, vec![1, 2, 3, 4, 7, 8]),
        (5, (1..=10).collect()),
    ] {
        let rows =
            AxisSelection::members((1..=m).map(|j| usize::try_from(position(5, m, j)).unwrap()));
        let result: Tensor<_, _, 2> = (&source)
            .result_in(NEW_OBJ)
            .extract_slice(Selection([rows, AxisSelection::ALL]))?
            .finish();
        for (i, x) in expected.into_iter().enumerate() {
            assert_eq!(result.read_component(Flat(i + 1))?, real(x));
        }
    }
    Ok(())
}

fn advance() -> Result<()> {
    let real = |v| Scalar::<Real, F64>::__literal([v]).unwrap();
    let x = Vector::new(axis(2)?, Values([real(1.), real(7.)]))?;
    let v = Vector::new(axis(2)?, Values([real(2.), real(8.)]))?;
    let a = Vector::new(axis(2)?, Values([real(4.), real(9.)]))?;
    // A zero step for the second member excludes it from both updates.
    let h = Vector::new(axis(2)?, Values([real(0.5), real(0.)]))?;
    let increment = |z: &Vector<Real, F64>| -> Result<_> {
        Ok(z.result_in(NEW_OBJ)
            .componentwise_multiplication(&h, Pairing::ALIGNED)?
            .finish())
    };
    let next_v = (&v)
        .result_in(NEW_OBJ)
        .componentwise_addition(&increment(&a)?, Pairing::ALIGNED)?
        .finish();
    assert_eq!(next_v.read_component(Flat(1))?, real(4.));
    assert_eq!(next_v.read_component(Flat(2))?, real(8.));
    for (velocity, expected) in [(&v, 2.), (&next_v, 3.)] {
        let next_x = (&x)
            .result_in(NEW_OBJ)
            .componentwise_addition(&increment(velocity)?, Pairing::ALIGNED)?
            .finish();
        assert_eq!(next_x.read_component(Flat(1))?, real(expected));
        assert_eq!(next_x.read_component(Flat(2))?, real(7.));
    }
    let norm = (&next_v)
        .result_in(NEW_OBJ)
        .inner_product(
            &increment(&next_v)?,
            Pairing::ALIGNED,
            InnerProduct::EUCLIDEAN,
        )?
        .finish();
    assert_eq!(norm, real(8.));
    let (x, v) = (
        (&v).result_in(NEW_OBJ).copy()?.finish(),
        (&x).result_in(NEW_OBJ).copy()?.finish(),
    );
    assert_eq!(x.read_component(Flat(1))?, real(2.));
    assert_eq!(v.read_component(Flat(1))?, real(1.));
    Ok(())
}

fn exterior_product() -> Result<()> {
    let value = |re, im| Scalar::<Complex, F64>::__literal([re, im]).unwrap();
    let u = Vector::new(axis(2)?, Values([value(0., 1.), value(0., 2.)]))?;
    let v = Vector::new(axis(2)?, Values([value(3., 0.), value(4., 0.)]))?;
    let uv = (&u)
        .result_in(NEW_OBJ)
        .outer_product(&v, Conjugation::NEITHER)?
        .finish();
    let vu = (&v)
        .result_in(NEW_OBJ)
        .outer_product(&u, Conjugation::NEITHER)?
        .finish();
    let wedge = (&uv)
        .result_in(NEW_OBJ)
        .componentwise_subtraction(&vu, Pairing::ALIGNED)?
        .finish();
    for (i, im) in [0., -2., 2., 0.].into_iter().enumerate() {
        assert_eq!(wedge.read_component(Flat(i + 1))?, value(0., im));
    }
    Ok(())
}

fn continuation() -> Result<()> {
    let pool = |n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    };
    let law = Normal(scalar!(Real, F64, 0.)?, Variance(scalar!(Real, F64, 1.)?));
    let mut stream = RandomStream::new(Seed::fixed(731))?.branch("continuation")?;
    let n = 65539;
    let (parts, expected) = pool(1).install(|| -> Result<_> {
        assert_eq!(Runtime::current()?.cpu_threads(), 1);
        let _: Vector<Real, F64> = Vector::new(axis(n)?, Random(&mut stream, Draw::NEXT, law))?;
        let parts = Dataset::new([("stream", &stream as &dyn Capture)], Metadata::new())?
            .serialize(Purpose::CHECKPOINT)?
            .parts();
        let mut expected = Vec::new();
        for _ in 0..4 {
            expected.push(Vector::<Real, F64>::new(
                axis(n)?,
                Random(&mut stream, Draw::NEXT, law),
            )?);
        }
        Ok((parts, expected))
    })?;
    for count in [6, 12] {
        pool(count).install(|| -> Result<()> {
            assert_eq!(Runtime::current()?.cpu_threads(), count);
            let mut resumed: RandomStream = Snapshot::from_parts(parts.clone())?
                .deserialize(Roots::ALL, Restore::WORKING)?
                .take("stream")?;
            assert_eq!(resumed.describe().cursor, Some(1));
            for reference in &expected {
                let x: Vector<Real, F64> =
                    Vector::new(axis(n)?, Random(&mut resumed, Draw::NEXT, law))?;
                let pair = Dataset::new(
                    [("a", reference as &dyn Capture), ("b", &x)],
                    Metadata::new(),
                )?
                .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?
                .parts();
                assert!(pair.regions["a"].bytes() == pair.regions["b"].bytes());
            }
            assert_eq!(resumed.describe(), stream.describe());
            Ok(())
        })?;
    }
    Ok(())
}

#[test]
fn caller_rules_and_cross_worker_restart() -> Result<()> {
    Runtime::DEFAULT.execute_on(CPU).bitwise(true).start()?;
    sample_positions()?;
    advance()?;
    exterior_product()?;
    continuation()
}
