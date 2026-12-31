//! Replay and failure recovery for the public indexed stream contract.
use wishbone::{Category, Result, prelude::*, random::*, serialization::*};
fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}
fn same_bits(a: &dyn Capture, b: &dyn Capture) -> Result<()> {
    let s = Dataset::new([("a", a), ("b", b)], Metadata::new())?
        .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?
        .parts();
    assert!(s.regions["a"].bytes() == s.regions["b"].bytes());
    Ok(())
}

#[test]
fn stream_replay_and_atomic_cursor() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let root = RandomStream::new(Seed::fixed(731))?;
    assert!(root.branch("").is_err());
    let mut stream = root.branch("example.normal")?;
    let z = scalar!(Real, F64, 0.)?;
    let sigma = scalar!(Real, F64, 1.)?;
    let law = Normal(z, StandardDeviation(sigma));
    let make = |workers| -> Result<Vector<Real, F64>> {
        rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap()
            .install(|| Vector::new(axis(65539)?, Random(&stream, Draw::at(0), law)))
    };
    let x = make(1)?;
    let y = make(8)?;
    same_bits(&x, &y)?;
    let partition = Vector::new(
        axis(17)?,
        Random(&stream, Draw::at(0).origin(Canonical([65523])), law),
    )?;
    for k in 1..=17 {
        assert_eq!(
            partition.read_component(Flat(k))?,
            x.read_component(Flat(65522 + k))?
        );
    }
    assert_eq!(stream.describe().cursor, Some(0));
    let empty: Vector<Real, F64> = Vector::new(axis(0)?, Random(&mut stream, Draw::NEXT, law))?;
    assert_eq!(empty.describe().shape, [0]);
    assert!(
        Vector::<Real, F64>::new(
            axis(0)?,
            Random(
                &mut stream,
                Draw::NEXT,
                Normal(z, Variance(scalar!(Real, F64, -1.)?))
            )
        )
        .is_err()
    );
    assert_eq!(stream.describe().cursor, Some(0));
    let mut seq = Vector::new(axis(65539)?, Random(&mut stream, Draw::NEXT, law))?;
    same_bits(&x, &seq)?;
    let id = seq.describe().storage.id;
    (&mut seq)
        .result_in(SAME_OBJ)
        .sample_from(Random(&mut stream, Draw::NEXT, law))?
        .finish();
    assert_eq!(seq.describe().storage.id, id);
    assert_eq!(stream.describe().cursor, Some(2));
    let explicit = (&x)
        .result_in(NEW_OBJ)
        .sample_from(Random(&stream, Draw::at(1), law))?
        .finish();
    same_bits(&seq, &explicit)?;
    assert_ne!(id, explicit.describe().storage.id);
    let bad = Uniform(Excluded(z), Excluded(z));
    assert!(
        (&mut seq)
            .result_in(SAME_OBJ)
            .sample_from(Random(&mut stream, Draw::NEXT, bad))
            .is_err()
    );
    same_bits(&seq, &explicit)?;
    assert_eq!(stream.describe().cursor, Some(2));

    let signed: Vector<Real, I8> = Vector::new(
        axis(65539)?,
        Random(
            &stream,
            Draw::at(9),
            Uniform(
                Excluded(scalar!(Real, I8, -4)?),
                Excluded(scalar!(Real, I8, 4)?),
            ),
        ),
    )?;
    let support = [
        scalar!(Real, I8, -3)?,
        scalar!(Real, I8, -2)?,
        scalar!(Real, I8, -1)?,
        scalar!(Real, I8, 0)?,
        scalar!(Real, I8, 1)?,
        scalar!(Real, I8, 2)?,
        scalar!(Real, I8, 3)?,
    ];
    let mut frequency = [0usize; 7];
    let floats: Vector<Real, F64> = Vector::new(
        axis(65539)?,
        Random(&stream, Draw::at(10), Uniform(Included(z), Excluded(sigma))),
    )?;
    let values = Dataset::new([("v", &floats as &dyn Capture)], Metadata::new())?
        .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?
        .parts();
    let bytes = values.regions["v"].bytes();
    assert_eq!(bytes.len(), 65539 * 8);
    for (i, value) in bytes.as_chunks::<8>().0.iter().enumerate() {
        let x = f64::from_le_bytes(*value);
        assert!((0.0..1.0).contains(&x));
        assert_eq!((x * (1u64 << 53) as f64).fract(), 0.0);
        let v = signed.read_component(Flat(i + 1))?;
        frequency[support.iter().position(|s| s == &v).unwrap()] += 1;
    }
    assert!(
        frequency
            .iter()
            .all(|&count| (8600..10100).contains(&count))
    );
    let mut test_matrix = root.branch("exact")?;
    let constant = Normal(sigma, Variance(z));
    let failed = Matrix::<Real, F64>::new(
        axis(2)?,
        axis(2)?,
        Random(&mut test_matrix, Draw::NEXT, constant),
        Property::ZERO_DIAGONAL,
    );
    assert_eq!(failed.unwrap_err().category, Category::Constraint);
    assert_eq!(test_matrix.describe().cursor, Some(0));
    let mut indexed = root.branch("keys")?;
    let set = IndexSet::new(["A", "B", "C"])?;
    let a = Axis::new(3, Some((&set, set.members().to_vec())), Some("i"))?;
    let b = Axis::new(
        3,
        Some((&set, set.members().iter().rev().cloned().collect())),
        Some("i"),
    )?;
    let t = Vector::new(a.clone(), Random(&mut indexed, Draw::NEXT, law))?;
    let u = Vector::new(b, Random(&indexed, Draw::at(0), law))?;
    for member in set.members() {
        assert_eq!(
            t.read_component(ByIndex([member]))?,
            u.read_component(ByIndex([member]))?
        );
    }
    let foreign = IndexSet::new(["A", "B", "C"])?;
    let wrong = Axis::new(3, Some((&foreign, foreign.members().to_vec())), Some("i"))?;
    assert!(Vector::<Real, F64>::new(wrong, Random(&mut indexed, Draw::NEXT, law)).is_err());
    assert_eq!(indexed.describe().cursor, Some(1));
    let snap = Dataset::new(
        [("stream", &indexed as &dyn Capture), ("axis", &a)],
        Metadata::new(),
    )?
    .serialize(Purpose::CHECKPOINT)?;
    let mut roots =
        Snapshot::from_parts(snap.parts())?.deserialize(Roots::ALL, Restore::WORKING)?;
    let mut restored = roots.take::<RandomStream>("stream")?;
    let recovered_axis = roots.take::<Axis>("axis")?;
    let resumed = Vector::new(recovered_axis, Random(&mut restored, Draw::NEXT, law))?;
    let uninterrupted = Vector::new(a, Random(&mut indexed, Draw::NEXT, law))?;
    same_bits(&resumed, &uninterrupted)?;
    assert_eq!(restored.describe(), indexed.describe());
    let integers = root.branch("integer")?;
    let lo = scalar!(Real, I128, -170141183460469231731687303715884105728)?;
    let hi = scalar!(Real, I128, 170141183460469231731687303715884105727)?;
    let uniform = Uniform(Included(lo), Included(hi));
    let full: Scalar<Real, I128> = Scalar::new(Random(&integers, Draw::at(10), uniform))?;
    let repeated = Scalar::new(Random(&integers, Draw::at(10), uniform))?;
    assert_eq!(full, repeated);
    let singleton = Uniform(
        Excluded(scalar!(Real, I8, -1)?),
        Excluded(scalar!(Real, I8, 1)?),
    );
    assert_eq!(
        Scalar::new(Random(&integers, Draw::at(0), singleton))?,
        scalar!(Real, I8, 0)?
    );
    let next = (&sigma).result_in(NEW_OBJ).next_up()?.finish();
    assert!(
        Scalar::<Real, F64>::new(Random(
            &integers,
            Draw::at(0),
            Uniform(Excluded(sigma), Excluded(next))
        ))
        .is_err()
    );
    let selected = Scalar::new(Random(
        &integers,
        Draw::at(0),
        Uniform(Included(sigma), Excluded(next)),
    ))?;
    assert_eq!(selected, sigma);
    assert_eq!(
        Scalar::<Real, U32>::new(Random(&integers, Draw::at(2), Bernoulli(sigma)))?,
        scalar!(Real, U32, 1)?
    );
    assert_eq!(
        Scalar::<Complex, F32>::new(Random(&integers, Draw::at(3), Bernoulli(z)))?,
        scalar!(Complex, F32, 0., 0.)?
    );
    Ok(())
}

#[cfg(feature = "cuda")]
#[test]
#[ignore = "requires an admitted CUDA partition"]
fn required_device_does_not_advance_unsupported_draw() -> Result<()> {
    use wishbone::runtime::*;
    Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(RAM, gib(8))
        .limit(VRAM, per_device(gib(8)))
        .bitwise(true)
        .execute_on(GPU)
        .start()?;
    let mut stream = RandomStream::new(Seed::fixed(731))?;
    let law = Normal(
        scalar!(Real, F64, 0.)?,
        StandardDeviation(scalar!(Real, F64, 1.)?),
    );
    let err =
        Vector::<Real, F64>::new(axis(17)?, Random(&mut stream, Draw::NEXT, law)).unwrap_err();
    assert_eq!(err.category, Category::Unsupported);
    assert_eq!(stream.describe().cursor, Some(0));
    let zero = scalar!(Real, F64, 0.)?;
    let one = scalar!(Real, F64, 1.)?;
    macro_rules! exact {
        ($ty:ty,$law:expr) => {{
            let law = $law;
            let v: Vector<Real, $ty> =
                Vector::new(axis(65539)?, Random(&mut stream, Draw::NEXT, law))?;
            let i = stream.describe().cursor.unwrap() - 1;
            let expected = (&v)
                .result_in(NEW_OBJ)
                .execute_on(CPU)
                .sample_from(Random(&stream, Draw::at(i), law))?
                .finish();
            same_bits(&v, &expected)?;
            let next = (&v)
                .result_in(NEW_OBJ)
                .execute_on(GPU)
                .sample_from(Random(&stream, Draw::at(i + 1), law))?
                .finish();
            let expected = (&v)
                .result_in(NEW_OBJ)
                .execute_on(CPU)
                .sample_from(Random(&stream, Draw::at(i + 1), law))?
                .finish();
            same_bits(&next, &expected)?;
        }};
    }
    exact!(F64, Uniform(Included(zero), Excluded(one)));
    exact!(
        F32,
        Uniform(
            Excluded(scalar!(Real, F32, 0.)?),
            Included(scalar!(Real, F32, 1.)?)
        )
    );
    exact!(
        I32,
        Uniform(
            Included(scalar!(Real, I32, -13)?),
            Included(scalar!(Real, I32, 53)?)
        )
    );
    exact!(
        I64,
        Uniform(
            Included(scalar!(Real, I64, -9223372036854775808)?),
            Included(scalar!(Real, I64, 9223372036854775807)?)
        )
    );
    exact!(U32, Bernoulli(scalar!(Real, F64, 0.25)?));
    exact!(U64, Bernoulli(one));
    Ok(())
}
