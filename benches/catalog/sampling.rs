use super::*;
use wishbone::{
    discrete::Boundary,
    random::{generator::Generator as G, *},
};

fn streams() {
    case!(
        "RandomStream.indexed IndexedWords.word IndexedWords.fill IndexedWords.with_words PreparedWords.word",
        {
            let root = RandomStream::new(G::INDEXED_SPLITMIX64.seeded(Seed::fixed(17)))?;
            let event = root.indexed(2, 3)?;
            assert_eq!(
                event.with_words(|words| Ok(words.word(Component(4, 1, 1))))?,
                0x7c0c_4acd_2135_f99e
            );
            let mut block = [0u64; 5];
            event.fill(Items(4, 2), &mut block)?;
            assert_eq!(event.word(Component(4, 1, 1))?, 0x7c0c_4acd_2135_f99e);
            for (i, value) in block.into_iter().enumerate() {
                let item = 4 + i as u64 / 2;
                assert_eq!(value, event.word(Component(item, i as u64 % 2, 0))?);
            }
        }
    );
    case!(
        "RandomStream.new RandomStream.describe RandomStream.branch Seed.fixed Seed.ENTROPY",
        {
            let stream = RandomStream::new(Seed::ENTROPY)?;
            let replay = RandomStream::new(Seed::fixed(stream.describe().seed))?;
            assert_eq!(
                stream.branch("part")?.describe(),
                replay.branch("part")?.describe()
            );
        }
    );
    case!(
        concat!(
            "Generator.seeded Generator.INDEXED_SPLITMIX64 ctor.Word Draw.at Draw.coordinates ",
            "Namespace.Named Namespace.Numeric Coordinates.Component Coordinates.Items ctor.Component ",
            "ctor.Items",
        ),
        {
            let make = || RandomStream::new(G::INDEXED_SPLITMIX64.seeded(Seed::fixed(731)));
            let d = Draw::at(5).coordinates(
                Namespace::Named("hello".into()),
                Coordinates::Component(Component(7, 2, 0)),
            );
            let x: Scalar<Real, U64> = Scalar::new(Random(&make()?, d, Word))?;
            assert_eq!(x, scalar!(Real, U64, 0xf29cf1a3268a5853));
            let d =
                Draw::at(5).coordinates(Namespace::Numeric(59), Coordinates::Items(Items(7, 3)));
            let v: Vector<Real, U64> = Vector::new(axis(), Random(&make()?, d, Word))?;
            let y: Scalar<Real, U64> = Scalar::new(Random(
                &make()?,
                Draw::at(5).coordinates(59u64, Component(7, 2, 0)),
                Word,
            ))?;
            assert_eq!(v.read_component(Flat(3))?, y);
        }
    );
    case!(
        concat!(
            "Generator.PCG64 Generator.PCG64_MCG Generator.SMALL_RNG Generator.CHACHA8 ",
            "Generator.CHACHA12 Generator.CHACHA20 NativeStream.new NativeStream.describe Draw.NEXT ",
            "ctor.Next",
        ),
        {
            for engine in [
                G::PCG64,
                G::PCG64_MCG,
                G::SMALL_RNG,
                G::CHACHA8,
                G::CHACHA12,
                G::CHACHA20,
            ] {
                let mut s = NativeStream::new(engine, Seed::fixed(3))?;
                let mut t = NativeStream::new(engine, Seed::fixed(3))?;
                let law = Uniform(Included(real!(0.)), Excluded(real!(1.)));
                let v = V::new(axis(), Random(&mut s, Draw::NEXT, law))?;
                let w = V::new(axis(), Random(&mut t, Next, law))?;
                assert_eq!(v.read_component(Flat(2))?, w.read_component(Flat(2))?);
                assert_eq!(s.describe().requests, 1);
            }
        }
    );
    case!("Draw.origin ctor.Random", {
        let r = RandomStream::new(Seed::fixed(5))?;
        let law = Normal(real!(0.), StandardDeviation(real!(1.)));
        let v = V::new(axis(), Random(&r, Draw::at(1), law))?;
        let w = V::new(
            Axis::new(1, None),
            Random(&r, Draw::at(1).origin(Canonical([2])), law),
        )?;
        assert_eq!(v.read_component(Flat(2))?, w.read_component(Flat(1))?);
    });
}

fn laws() {
    let z = real!(0.);
    let a = real!(1.);
    let b = real!(2.);
    let q = real!(0.25);
    let n = scalar!(Real, U32, 2);
    macro_rules! replay {
        ($labels:literal,$t:ident,$law:expr) => {
            case!($labels, {
                let r = RandomStream::new(Seed::fixed(59))?;
                let draw = || Vector::<Real, $t>::new(axis(), Random(&r, Draw::at(0), $law));
                let first = draw()?;
                let other = draw()?;
                for i in 1..=3 {
                    let x = first.read_component(Flat(i))?;
                    assert!(x.is_finite());
                    assert_eq!(x, other.read_component(Flat(i))?);
                }
            });
        };
    }
    replay!(
        "ctor.Uniform Bound.Excluded Bound.Included",
        F64,
        Uniform(Bound::Included(z), Bound::Excluded(a))
    );
    replay!(
        "ctor.Normal ctor.StandardDeviation",
        F64,
        Normal(z, StandardDeviation(a))
    );
    replay!("ctor.Exponential ctor.Rate", F64, Exponential(Rate(b)));
    replay!("ctor.LogNormal", F64, LogNormal(z, StandardDeviation(a)));
    replay!("ctor.Gamma ctor.Scale", F64, Gamma(b, Scale(a)));
    replay!("ctor.Beta", F64, Beta(a, b));
    replay!("ctor.Weibull", F64, Weibull(b, Scale(a)));
    replay!("ctor.Cauchy", F64, Cauchy(z, Scale(a)));
    replay!("ctor.StudentT", F64, StudentT(b));
    replay!("ctor.ChiSquared", F64, ChiSquared(b));
    replay!(
        "ctor.PowerLaw ctor.Exponent",
        F64,
        PowerLaw(Included(a), Excluded(b), Exponent(a))
    );
    replay!("ctor.Bernoulli", U32, Bernoulli(q));
    replay!("ctor.Binomial", U32, Binomial(n, q));
    replay!("ctor.Poisson ctor.Mean", U32, Poisson(Mean(b)));
    replay!("ctor.Geometric", U32, Geometric(q, Count::FAILURES));
    replay!(
        "ctor.NegativeBinomial",
        U32,
        NegativeBinomial(n, q, Count::TRIALS)
    );
    replay!(
        "ctor.Hypergeometric",
        U32,
        Hypergeometric(scalar!(Real, U32, 6), n, n)
    );
    replay!("ctor.UniformDirection", F64, UniformDirection);
    case!("ctor.Cartesian ctor.CircularNormal ctor.Variance", {
        let r = RandomStream::new(Seed::fixed(3))?;
        let m = scalar!(Complex, F64, 1., 2.);
        let x: Scalar<Complex, F64> =
            Scalar::new(Random(&r, Draw::at(0), CircularNormal(m, Variance(z))))?;
        let y: Scalar<Complex, F64> = Scalar::new(Random(
            &r,
            Draw::at(0),
            Cartesian(Normal(a, Variance(z)), Normal(b, Variance(z))),
        ))?;
        assert_eq!(x, m);
        assert_eq!(y, m);
    });
}

fn joint() {
    let z = real!(0.);
    let a = real!(1.);
    let b = real!(2.);
    let two = || Axis::new(2, None);
    case!(
        "ctor.ExactComposition ctor.Permutation ctor.WithoutReplacement Weighting.EQUAL ctor.Weighting",
        {
            let mut r = RandomStream::new(Seed::fixed(4))?;
            let v = Vector::new(two(), Values([a, b]))?;
            let u = scalar!(Real, U16, 1);
            let counts = Vector::new(two(), Fill(u))?;
            for sample in [
                Vector::new(
                    two(),
                    Random(&mut r, Draw::NEXT, ExactComposition(&v, &counts)),
                )?,
                Vector::new(two(), Random(&mut r, Draw::NEXT, Permutation(&v)))?,
                Vector::new(
                    two(),
                    Random(&mut r, Draw::NEXT, WithoutReplacement(&v, Weighting::EQUAL)),
                )?,
            ] {
                assert_ne!(
                    sample.read_component(Flat(1))?,
                    sample.read_component(Flat(2))?
                );
            }
        }
    );
    case!("ctor.MultivariateNormal ctor.Covariance ctor.Factor", {
        let r = RandomStream::new(Seed::fixed(59))?;
        let means = Vector::new(two(), Fill(z))?;
        let covariance = Matrix::new(
            two(),
            two(),
            Values([a, b, b, real!(4.)]),
            Property::SYMMETRIC,
        )?;
        let factor = Matrix::new(two(), Axis::new(1, None), Values([a, b]), Property::GENERAL)?;
        let x = F::new(
            axis(),
            two(),
            Random(
                &r,
                Draw::at(0),
                MultivariateNormal(&means, Covariance(&covariance)),
            ),
        )?;
        let y = F::new(
            axis(),
            two(),
            Random(&r, Draw::at(0), MultivariateNormal(&means, Factor(&factor))),
        )?;
        for i in 1..=6 {
            assert_eq!(x.read_component(Flat(i))?, y.read_component(Flat(i))?);
        }
    });
    case!("ctor.Along ctor.Mixture", {
        let r = RandomStream::new(Seed::fixed(13))?;
        let w = Vector::new(two(), Values([a, z]))?;
        let mix = [Normal(a, Variance(z)), Normal(b, Variance(z))];
        let x = V::new(two(), Random(&r, Draw::at(0), Mixture(&w, &mix)))?;
        assert_eq!(x.read_component(Flat(1))?, a);
        let low = V::new(two(), Fill(z))?;
        let high = V::new(two(), Fill(a))?;
        let range = Uniform(Included(Along(1, &low)), Excluded(Along(1, &high)));
        let y = V::new(two(), Random(&r, Draw::at(1), range))?;
        assert!(y.read_component(Flat(2))?.is_finite());
    });
    case!(
        "Random.sample_pair ctor.Joint ctor.ConditionalRows ctor.Increments ctor.Outcome",
        {
            let r = RandomStream::new(Seed::fixed(23))?;
            let p = V::new(two(), Values([a, z]))?;
            let dest = V::new(two(), Values([z, a]))?;
            let rows = [&dest, &p];
            let steps = Vector::new(
                two(),
                Values([scalar!(Real, I32, 1), scalar!(Real, I32, -1)]),
            )?;
            let (x, y) = Random(&r, Draw::at(0), Joint(&p, ConditionalRows(&two(), &rows)))
                .sample_pair([axis()], Outcome::POSITION)?;
            let (u, v) = Random(
                &r,
                Draw::at(0),
                Joint(&p, Increments(&steps, &p, Boundary::PERIODIC)),
            )
            .sample_pair([axis()], Outcome::POSITION)?;
            assert_eq!(x.read_component(Flat(1))?, scalar!(Real, Usize, 1));
            assert_eq!(y.read_component(Flat(1))?, scalar!(Real, Usize, 2));
            assert_eq!(u.read_component(Flat(2))?, x.read_component(Flat(1))?);
            assert_eq!(v.read_component(Flat(2))?, y.read_component(Flat(1))?);
        }
    );
}

pub fn check() {
    streams();
    laws();
    joint();
}
