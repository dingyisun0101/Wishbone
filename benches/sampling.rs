//! Run once per worker count. Compare the digest column before comparing time.
use sha2::{Digest, Sha256};
use std::{hint::black_box, time::Instant};
use wishbone::{Result, prelude::*, random::*, runtime::*, serialization::*};

const N: usize = 65_539;

fn digest(x: &dyn Capture) -> Result<String> {
    let parts = Dataset::new([("x", x)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?
        .parts();
    Ok(format!("{:x}", Sha256::digest(parts.regions["x"].bytes())))
}

fn main() -> Result<()> {
    let workers = std::env::args().nth(1).unwrap().parse::<usize>().unwrap();
    assert!((1..=12).contains(&workers));
    let start = Instant::now();
    let rt = Runtime::DEFAULT
        .limit(CPU, threads(workers))
        .limit(RAM, gib(8))
        .execute_on(CPU)
        .collect(SUMMARY)
        .start()?;
    let setup = start.elapsed().as_nanos();
    assert_eq!(rt.cpu_threads(), workers);
    println!("{workers},setup,0,{setup},-");
    let axis = Axis::new(N, None, None)?;
    let root = RandomStream::new(Seed::fixed(731))?;
    let zero = scalar!(Real, F64, 0.)?;
    let one = scalar!(Real, F64, 1.)?;
    macro_rules! measure {
        ($name:literal, $ty:ty, $law:expr) => {{
            let mut stream = root.branch($name)?;
            let law = $law;
            let start = Instant::now();
            let mut v: Vector<Real, $ty> =
                Vector::new(axis.clone(), Random(&mut stream, Draw::NEXT, law))?;
            let ns = start.elapsed().as_nanos();
            println!("{workers},{},0,{ns},{}", $name, digest(&v)?);
            let id = v.describe().storage.id;
            for draw in 1..=11 {
                let start = Instant::now();
                (&mut v)
                    .result_in(SAME_OBJ)
                    .sample_from(Random(&mut stream, Draw::NEXT, law))?
                    .finish();
                black_box(&v);
                let ns = start.elapsed().as_nanos();
                assert_eq!(stream.describe().cursor, Some(draw + 1));
                assert_eq!(v.describe().storage.id, id);
                let hash = digest(&v)?;
                let replay: Vector<Real, $ty> =
                    Vector::new(axis.clone(), Random(&stream, Draw::at(draw), law))?;
                assert_eq!(hash, digest(&replay)?);
                println!("{workers},{},{draw},{ns},{hash}", $name);
            }
        }};
    }
    measure!("normal", F64, Normal(zero, StandardDeviation(one)));
    measure!("unit", F64, Uniform(Included(zero), Excluded(one)));
    measure!(
        "integer",
        I32,
        Uniform(
            Included(scalar!(Real, I32, -13)?),
            Included(scalar!(Real, I32, 53)?)
        )
    );
    measure!("bernoulli", U32, Bernoulli(scalar!(Real, F64, 0.25)?));
    Ok(())
}
