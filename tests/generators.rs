//! Reference streams independent of runtime worker count.
use rand::{Rng, SeedableRng, rngs::SmallRng};
use rand_chacha::{ChaCha8Rng, ChaCha12Rng, ChaCha20Rng};
use rand_distr::Distribution;
use rand_pcg::{Pcg64, Pcg64Mcg};
use wishbone::{
    Result,
    prelude::*,
    random::{
        generator::{Generator as G, Native},
        *,
    },
    serialization::*,
};
fn axis(n: usize) -> Result<Axis> {
    Axis::new(n, None, None)
}
fn reference<R: Rng + SeedableRng>(kind: Native) -> Result<()> {
    let mut master = SmallRng::seed_from_u64(731);
    let mut lanes: Vec<_> = (0..32).map(|_| R::from_rng(&mut master)).collect();
    let mut s = NativeStream::new(kind, Seed::fixed(731))?;
    let z = scalar!(Real, F64, 0.0)?;
    let u = scalar!(Real, F64, 1.0)?;
    for n in [0usize, 17, 65539, 1024] {
        let v = Vector::new(
            axis(n)?,
            Random(&mut s, Draw::NEXT, Uniform(Included(z), Excluded(u))),
        )?;
        let d = rand_distr::Uniform::new(0.0f64, 1.0).unwrap();
        for i in 0..n {
            let x = d.sample(&mut lanes[i / n.div_ceil(32)]);
            assert_eq!(v.read_component(Flat(i + 1))?, Scalar::__literal([x])?);
        }
    }
    let snap = Dataset::new([("rng", &s as &dyn Capture)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?;
    let mut copy: NativeStream = Snapshot::from_parts(snap.parts())?
        .deserialize(Roots::ALL, Restore::WORKING)?
        .take("rng")?;
    assert_eq!(copy.describe(), s.describe());
    assert_eq!(s.describe().requests, 3);
    let _: Vector<Real, F64> = Vector::new(
        axis(500)?,
        Random(&mut s, Draw::NEXT, Normal(u, StandardDeviation(z))),
    )?;
    assert!(
        Matrix::<Real, F64>::new(
            axis(2)?,
            axis(2)?,
            Random(&mut s, Draw::NEXT, Uniform(Included(z), Excluded(u))),
            Property::ZERO_DIAGONAL
        )
        .is_err()
    );
    let normal = Normal(z, StandardDeviation(u));
    let a = Vector::new(axis(133)?, Random(&mut s, Draw::NEXT, normal))?;
    let b = Vector::new(axis(133)?, Random(&mut copy, Draw::NEXT, normal))?;
    let d = rand_distr::Normal::new(0.0f64, 1.0).unwrap();
    for i in 0..133 {
        let x = d.sample(&mut lanes[i / 5]);
        assert_eq!(a.read_component(Flat(i + 1))?, Scalar::__literal([x])?);
        assert_eq!(b.read_component(Flat(i + 1))?, Scalar::__literal([x])?);
    }
    Ok(())
}
#[test]
fn profiles() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let s = RandomStream::new(G::INDEXED_SPLITMIX64.seeded(Seed::fixed(731)))?;
    let v: Scalar<Real, U64> = Scalar::new(Random(
        &s,
        Draw::at(5).coordinates("hello", Component(7, 2, 0)),
        Word,
    ))?;
    assert_eq!(v, scalar!(Real, U64, 0xf29cf1a3268a5853)?);
    let direct = RandomStream::new(G::INDEXED_SPLITMIX64.seeded(Seed::fixed(731)))?;
    let v: Vector<Real, U64> = Vector::new(
        axis(6)?,
        Random(&direct, Draw::at(5).coordinates("hello", Items(7, 3)), Word),
    )?;
    assert_eq!(
        v.read_component(Flat(3))?,
        scalar!(Real, U64, 0xf29cf1a3268a5853)?
    );
    assert!(
        Vector::<Real, U64>::new(
            axis(6)?,
            Random(&direct, Draw::at(5).coordinates("hello", Items(7, 0)), Word)
        )
        .is_err()
    );
    let unit = Uniform(
        Included(scalar!(Real, F64, 0.0)?),
        Excluded(scalar!(Real, F64, 1.0)?),
    );
    let v = Vector::new(
        axis(6)?,
        Random(&direct, Draw::at(5).coordinates("hello", Items(7, 3)), unit),
    )?;
    let x = (0xf29cf1a3268a5853u64 >> 11) as f64 / (1u64 << 53) as f64;
    assert_eq!(v.read_component(Flat(3))?, Scalar::__literal([x])?);
    // Native staged-math 6e964b9 indexed.rs, host v1 at the explicit item addresses.
    let standard = || Draw::at(5).coordinates("hello", Items(7, 3));
    let left = Vector::new(
        axis(6)?,
        Random(
            &direct,
            standard(),
            Normal(
                scalar!(Real, F32, 0.)?,
                StandardDeviation(scalar!(Real, F32, 1.)?),
            ),
        ),
    )?;
    let right = Vector::new(
        axis(6)?,
        Random(
            &direct,
            standard(),
            Normal(
                scalar!(Real, F64, 0.)?,
                StandardDeviation(scalar!(Real, F64, 1.)?),
            ),
        ),
    )?;
    for (i, (f, d)) in [
        (0xbf6ce39e, 0xbfed9c72a52cf8ed),
        (0xbf09eb37, 0xbfe13d6710197c8a),
        (0x3e97a548, 0x3fd2f4a86db09096),
        (0x3f9aa77d, 0x3ff354ef6e860bd7),
        (0xbeba218b, 0xbfd74430f1879556),
        (0x3fa6ae9d, 0x3ff4d5d3dedff68b),
    ]
    .into_iter()
    .enumerate()
    {
        assert_eq!(
            left.read_component(Flat(i + 1))?,
            Scalar::__literal([f32::from_bits(f)])?
        );
        assert_eq!(
            right.read_component(Flat(i + 1))?,
            Scalar::__literal([f64::from_bits(d)])?
        );
    }
    reference::<Pcg64>(G::PCG64)?;
    reference::<Pcg64Mcg>(G::PCG64_MCG)?;
    reference::<SmallRng>(G::SMALL_RNG)?;
    reference::<ChaCha8Rng>(G::CHACHA8)?;
    reference::<ChaCha12Rng>(G::CHACHA12)?;
    reference::<ChaCha20Rng>(G::CHACHA20)?;
    Ok(())
}
