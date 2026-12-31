//! Fixed prospective comparison panel. The analysis consumes little-endian sample bytes.
use std::{path::PathBuf, time::Instant};
use wishbone::{prelude::*, random::*, runtime::*, serialization::*};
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
