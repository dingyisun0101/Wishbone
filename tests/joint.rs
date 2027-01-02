//! Group invariants, validation and transactional sampling through views.
use wishbone::{Result, prelude::*, random::*};
fn axis(n: usize) -> Axis {
    Axis::new(n, None)
}
#[test]
fn joint() -> Result<()> {
    Runtime::DEFAULT.start()?;
    separated_joint_domains()?;
    let root = RandomStream::new(Seed::fixed(3))?;
    let z = scalar!(Real, F64, 0.);
    let a = scalar!(Real, F64, 1.);
    let b = scalar!(Real, F64, 2.);
    let v = Vector::new(axis(2), Values([a, b]))?;
    let freq = Vector::new(
        axis(2),
        Values([scalar!(Real, U16, 5), scalar!(Real, U16, 8)]),
    )?;
    let mut s = root.branch("finite")?;
    let result = Vector::new(
        axis(13),
        Random(&mut s, Draw::NEXT, ExactComposition(&v, &freq)),
    )?;
    let mut ones = 0;
    for i in 1..=13 {
        ones += usize::from(result.read_component(Flat(i))? == a)
    }
    assert_eq!(ones, 5);
    let shuffled = Vector::new(axis(2), Random(&mut s, Draw::NEXT, Permutation(&v)))?;
    assert_ne!(
        shuffled.read_component(Flat(1))?,
        shuffled.read_component(Flat(2))?
    );
    let w = IntegerWeights::new(&freq)?;
    let selected = Vector::new(
        axis(2),
        Random(&mut s, Draw::NEXT, WithoutReplacement(&v, &w)),
    )?;
    assert_ne!(
        selected.read_component(Flat(1))?,
        selected.read_component(Flat(2))?
    );
    assert!(
        Vector::new(
            axis(3),
            Random(&mut s, Draw::NEXT, WithoutReplacement(&v, &w))
        )
        .is_err()
    );
    assert_eq!(s.describe().cursor, Some(3));
    let zero = Vector::new(axis(2), Values([z, z]))?;
    let cov = Matrix::new(
        axis(2),
        axis(2),
        Values([a, b, b, scalar!(Real, F64, 4.)]),
        Property::SYMMETRIC,
    )?;
    let factor = Matrix::new(axis(2), axis(1), Values([a, b]), Property::GENERAL)?;
    let mut g = root.branch("joint")?;
    let x: Family<Vector<Real, F64>> = Family::new(
        axis(29),
        axis(2),
        Random(&g, Draw::at(0), MultivariateNormal(&zero, Covariance(&cov))),
    )?;
    let y: Family<Vector<Real, F64>> = Family::new(
        axis(29),
        axis(2),
        Random(&g, Draw::at(0), MultivariateNormal(&zero, Factor(&factor))),
    )?;
    for i in 1..=29 {
        let first = x.read_component(Canonical([i, 1]))?;
        let second = x.read_component(Canonical([i, 2]))?;
        assert_eq!(first, y.read_component(Canonical([i, 1]))?);
        assert_eq!(second, y.read_component(Canonical([i, 2]))?);
        assert_eq!(
            second,
            (&first)
                .result_in(NEW_OBJ)
                .scalar_multiplication(&b)?
                .finish()
        );
    }
    for bad in [[a, b, b, a], [a, z, a, a], [z, a, a, z]] {
        let m = Matrix::new(axis(2), axis(2), Values(bad), Property::GENERAL)?;
        assert!(
            Family::<Vector<Real, F64>>::new(
                axis(0),
                axis(2),
                Random(
                    &mut g,
                    Draw::NEXT,
                    MultivariateNormal(&zero, Covariance(&m))
                )
            )
            .is_err()
        );
    }
    assert_eq!(g.describe().cursor, Some(0));
    let row = Axis::new(3, Some("i"));
    let col = Axis::new(2, Some("j"));
    let means = Matrix::new(
        row.clone(),
        col.clone(),
        Values([z, a, z, b, a, b]),
        Property::GENERAL,
    )?;
    let field = Tensor::new(
        [row.clone(), col.clone()],
        Random(
            &root,
            Draw::at(3),
            Normal(
                Along(["i", "j"], &means),
                StandardDeviation(Along("j", &zero)),
            ),
        ),
    )?;
    for i in 1..=6 {
        assert_eq!(
            field.read_component(Flat(i))?,
            means.read_component(Flat(i))?
        )
    }
    let mut field = field;
    let mut view: ViewMut<_, _, 1> =
        (&mut field).borrow_slice(Selection([AxisSelection::ALL, AxisSelection::fix(2)]))?;
    let mut rng = root.branch("view")?;
    (&mut view)
        .result_in(SAME_OBJ)
        .sample_from(Random(&mut rng, Draw::NEXT, Normal(z, Variance(z))))?
        .finish();
    assert!(
        (&mut view)
            .result_in(SAME_OBJ)
            .sample_from(Random(
                &mut rng,
                Draw::NEXT,
                Normal(z, Variance(scalar!(Real, F64, -1.)))
            ))
            .is_err()
    );
    assert_eq!(rng.describe().cursor, Some(1));
    for i in 1..=3 {
        assert_eq!(
            field.read_component(Canonical([i, 1]))?,
            means.read_component(Canonical([i, 1]))?
        );
        assert_eq!(field.read_component(Canonical([i, 2]))?, z)
    }
    let unit: Vector<Real, F64> = Vector::new(axis(1), Random(&s, Draw::at(0), UniformDirection))?;
    assert!([a, scalar!(Real, F64, -1.)].contains(&unit.read_component(Flat(1))?));
    let mean = scalar!(Complex, F64, 1., 2.);
    let sampled: Scalar<Complex, F64> = Scalar::new(Random(
        &root.branch("complex")?,
        Draw::at(0),
        CircularNormal(mean, Variance(z)),
    ))?;
    assert_eq!(sampled, mean);
    let prob = Vector::new(axis(2), Values([a, z]))?;
    let mix = [Normal(a, Variance(z)), Normal(b, Variance(z))];
    let x = Vector::new(axis(2), Random(&s, Draw::at(0), Mixture(&prob, &mix)))?;
    assert_eq!(x.read_component(Flat(1))?, a);
    Ok(())
}

fn separated_joint_domains() -> Result<()> {
    use wishbone::random::generator::Generator;
    let values = Vector::new(
        axis(8),
        Values([1., 2., 3., 4., 5., 6., 7., 8.].map(|x| scalar!(Real, F64, x))),
    )?;
    let z = scalar!(Real, U16, 0);
    let a = scalar!(Real, U16, 1);
    let left = Vector::new(axis(2), Values([a, z]))?;
    let right = Vector::new(axis(2), Values([z, a]))?;
    for stream in [
        RandomStream::new(Seed::fixed(218))?,
        RandomStream::new(Generator::INDEXED_SPLITMIX64.seeded(Seed::fixed(218)))?,
    ] {
        assert_eq!(stream.describe().version, 2);
        let mut counts = [0; 4];
        let one = scalar!(Real, F64, 1.);
        for i in 0..512 {
            let v = Vector::<Complex, F64>::new(
                axis(1),
                Random(
                    &stream,
                    Draw::at(i),
                    Cartesian(UniformDirection, UniformDirection),
                ),
            )?;
            let [a, b] = v.read_component(Flat(1))?.components();
            counts[2 * usize::from(a == one) + usize::from(b == one)] += 1;
        }
        assert!(counts.iter().all(|n| (80..176).contains(n)), "{counts:?}");
        let permute = || {
            Vector::<Complex, F64>::new(
                axis(8),
                Random(
                    &stream,
                    Draw::at(0),
                    Cartesian(Permutation(&values), Permutation(&values)),
                ),
            )
        };
        let (a, b) = (permute()?, permute()?);
        let mut distinct = false;
        for i in 1..=8 {
            let v = a.read_component(Flat(i))?;
            assert_eq!(v, b.read_component(Flat(i))?);
            let [l, r] = v.components();
            distinct |= l != r;
        }
        assert!(distinct);
        // Force opposite components of the same mixture at identical addresses.
        let mix = |weights: &IntegerWeights<U16>| {
            Vector::<Real, F64>::new(
                axis(8),
                Random(
                    &stream,
                    Draw::at(1),
                    Mixture(weights, &[UniformDirection, UniformDirection]),
                ),
            )
        };
        let l = mix(&IntegerWeights::new(&left)?)?;
        let r = mix(&IntegerWeights::new(&right)?)?;
        assert_ne!(l.read_component(Flat(1))?, r.read_component(Flat(1))?);
    }
    Ok(())
}
