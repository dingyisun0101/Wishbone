//! Fixed prospective comparison panel. The analysis consumes little-endian sample bytes.
use std::{path::PathBuf, time::Instant};
use wishbone::{discrete::Boundary, prelude::*, random::*, runtime::*, serialization::*};
fn main() -> std::result::Result<(), Box<dyn std::error::Error>> {
    let workers: usize = std::env::args().nth(1).unwrap().parse()?;
    assert!((1..=12).contains(&workers));
    Runtime::DEFAULT
        .limit(CPU, threads(workers))
        .limit(RAM, gib(8))
        .execute_on(CPU)
        .start()?;
    let dir = PathBuf::from(std::env::args().nth(2).unwrap());
    std::fs::create_dir_all(&dir)?;
    if std::env::args().nth(3).as_deref() == Some("joint") {
        return joint(workers, dir);
    }
    let stream = RandomStream::new(Seed::fixed(731))?.branch("qualification")?;
    let axis = Axis::new(131072, None, None)?;
    let z = scalar!(Real, F64, 0.)?;
    let q = scalar!(Real, F64, 0.25)?;
    let a = scalar!(Real, F64, 1.)?;
    let b = scalar!(Real, F64, 2.)?;
    let c = scalar!(Real, F64, 3.)?;
    let t = scalar!(Real, U32, 2)?;
    let p = Vector::new(
        Axis::new(3, None, None)?,
        Values([q, q, scalar!(Real, F64, 0.5)?]),
    )?;
    println!("workers,draw,samples,elapsed_ns");
    macro_rules! case {
        ($id:expr,$ty:ty,$law:expr) => {{
            let law = $law;
            let start = Instant::now();
            let values: Vector<Real, $ty> =
                Vector::new(axis.clone(), Random(&stream, Draw::at($id), law))?;
            let elapsed = start.elapsed().as_nanos();
            let parts = Dataset::new([("sample", &values as &dyn Capture)], Metadata::new())?
                .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?
                .parts();
            std::fs::write(
                dir.join(format!("{}.bin", $id)),
                parts.regions["sample"].bytes(),
            )?;
            println!("{workers},{},131072,{elapsed}", $id);
        }};
    }
    case!(0, F64, Uniform(Included(z), Excluded(a)));
    case!(1, F64, Normal(z, StandardDeviation(a)));
    case!(2, F64, Exponential(Rate(b)));
    case!(3, F64, LogNormal(z, StandardDeviation(a)));
    case!(4, F64, Gamma(b, Scale(a)));
    case!(5, F64, Beta(b, c));
    case!(6, F64, Weibull(b, Scale(a)));
    case!(7, F64, Cauchy(z, Scale(a)));
    case!(8, F64, StudentT(scalar!(Real, F64, 5.)?));
    case!(9, F64, ChiSquared(b));
    case!(
        10,
        F64,
        PowerLaw(Included(a), Excluded(scalar!(Real, F64, 4.)?), Exponent(a))
    );
    case!(11, U32, Bernoulli(q));
    case!(12, U32, Binomial(scalar!(Real, U32, 8)?, q));
    case!(13, U32, Poisson(Mean(c)));
    case!(14, U32, Geometric(q, Count::FAILURES));
    case!(15, U32, NegativeBinomial(t, q, Count::FAILURES));
    case!(
        16,
        U32,
        Hypergeometric(
            scalar!(Real, U32, 10)?,
            scalar!(Real, U32, 4)?,
            scalar!(Real, U32, 3)?
        )
    );
    case!(17, U32, Categorical(&p, Outcome::POSITION));
    case!(
        18,
        U32,
        Uniform(
            Included(scalar!(Real, U32, 0)?),
            Included(scalar!(Real, U32, 6)?)
        )
    );
    case!(19, F64, Normal(z, Variance(a)));
    Ok(())
}

fn joint(workers: usize, dir: PathBuf) -> std::result::Result<(), Box<dyn std::error::Error>> {
    // A live stream binds to an axis tuple. Reopen the fixed address space
    // independently for each rank, keeping all seven distinct draw numbers.
    let stream = RandomStream::new(Seed::fixed(731))?.branch("joint-qualification")?;
    let members = RandomStream::new(Seed::fixed(731))?.branch("joint-qualification")?;
    let axis = Axis::new(131072, None, None)?;
    let two = Axis::new(2, None, None)?;
    let z = scalar!(Real, F64, 0.)?;
    let a = scalar!(Real, F64, 1.)?;
    let neg = scalar!(Real, F64, -1.)?;
    let half = scalar!(Real, F64, 0.5)?;
    let q = scalar!(Real, F64, 0.25)?;
    let t = scalar!(Real, F64, 0.75)?;
    let mean = Vector::new(two.clone(), Values([z, z]))?;
    let cov = Matrix::new(
        two.clone(),
        two.clone(),
        Values([a, half, half, a]),
        Property::SYMMETRIC,
    )?;
    let factor = Matrix::new(
        two.clone(),
        two.clone(),
        Values([a, z, neg, a]),
        Property::GENERAL,
    )?;
    println!("workers,draw,groups,elapsed_ns,peak_reserved_bytes");
    let store = |id: usize,
                 start: Instant,
                 samples: &[&dyn Capture]|
     -> std::result::Result<(), Box<dyn std::error::Error>> {
        let ns = start.elapsed().as_nanos();
        println!(
            "{workers},{id},131072,{ns},{}",
            Runtime::current()?.memory_usage().1
        );
        let mut data = Vec::new();
        for &sample in samples {
            let parts = Dataset::new([("sample", sample)], Metadata::new())?
                .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?
                .parts();
            data.extend_from_slice(parts.regions["sample"].bytes());
        }
        std::fs::write(dir.join(format!("{id}.bin")), data)?;
        Ok(())
    };
    macro_rules! group {
        ($source:ident,$i:literal,$ty:ty,$law:expr, $($axis:expr),+) => {{
            let start = Instant::now();
            let values = <$ty>::new($($axis,)+ Random(&$source,Draw::at($i),$law))?;
            store($i,start,&[&values])?;
        }};
    }
    group!(
        stream,
        0,
        Family<Vector<Real, F64>>,
        MultivariateNormal(&mean, Covariance(&cov)),
        axis.clone(),
        two.clone()
    );
    group!(
        stream,
        1,
        Family<Vector<Real, F64>>,
        MultivariateNormal(&mean, Factor(&factor)),
        axis.clone(),
        two.clone()
    );
    group!(members, 2, Vector<Complex,F64>, CircularNormal(scalar!(Complex,F64,0.,0.)?,Variance(scalar!(Real,F64,2.)?)),axis.clone());
    group!(
        stream,
        3,
        Family<Vector<Real, F64>>,
        UniformDirection,
        axis.clone(),
        Axis::new(3, None, None)?
    );
    let p = Vector::new(two.clone(), Values([q, t]))?;
    let atoms = [Normal(neg, Variance(z)), Normal(a, Variance(z))];
    group!(members, 4, Vector<Real,F64>, Mixture(&p,&atoms),axis.clone());
    let m = Matrix::new(
        two.clone(),
        two.clone(),
        Values([t, q, half, half]),
        Property::GENERAL,
    )?;
    let start = Instant::now();
    let (x, y) = Random(&members, Draw::at(5), Joint(&p, &m))
        .sample_pair([axis.clone()], Outcome::POSITION)?;
    store(5, start, &[&x, &y])?;
    let steps = Vector::new(
        two,
        Values([scalar!(Real, I32, 1)?, scalar!(Real, I32, 0)?]),
    )?;
    let start = Instant::now();
    let (x, y) = Random(
        &members,
        Draw::at(6),
        Joint(&p, Increments(&steps, &p, Boundary::PERIODIC)),
    )
    .sample_pair([axis], Outcome::POSITION)?;
    store(6, start, &[&x, &y])?;
    Ok(())
}
