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

// Replay from the CPU after timing. The normal transform is the only
// numerical law in this panel. All other result bytes must agree exactly.
fn compare(name: &str, x: &dyn Capture, y: &dyn Capture) -> Result<f64> {
    let parts = Dataset::new([("x", x), ("y", y)], Metadata::new())?
        .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?
        .parts();
    let a = parts.regions["x"].bytes();
    let b = parts.regions["y"].bytes();
    if name != "normal" {
        assert!(a == b);
        return Ok(0.);
    }
    assert_eq!((a.len(), b.len()), (N * 8, N * 8));
    let mut max = 0.0_f64;
    for (a, b) in a.as_chunks::<8>().0.iter().zip(b.as_chunks::<8>().0) {
        let delta = (f64::from_le_bytes(*a) - f64::from_le_bytes(*b)).abs();
        assert!(delta <= 1e-13);
        max = max.max(delta);
    }
    Ok(max)
}

fn main() -> Result<()> {
    let mode = std::env::args().nth(1).unwrap();
    let gpu = matches!(mode.as_str(), "gpu" | "automatic");
    let workers = if gpu {
        12
    } else {
        mode.parse::<usize>().unwrap()
    };
    assert!((1..=12).contains(&workers));
    let start = Instant::now();
    let config = Runtime::DEFAULT
        .log_from(NORMAL)
        .limit(CPU, threads(workers))
        .limit(RAM, gib(8))
        .collect(SUMMARY);
    let rt = if gpu {
        config
            .limit(GPU, devices(1))
            .limit(GPU, percent(70))
            .limit(VRAM, per_device(gib(8)))
            .execute_on(if mode == "gpu" {
                Execution::Gpu
            } else {
                AUTOMATIC
            })
    } else {
        config.execute_on(CPU)
    }
    .start()?;
    let setup = start.elapsed().as_nanos();
    assert_eq!(rt.cpu_threads(), workers);
    if gpu {
        eprintln!("GPU allocation {:?}", rt.gpu_usage()?);
    }
    println!("{mode},setup,0,{setup},-,0");
    let axis = Axis::new(N, None, None)?;
    let root = RandomStream::new(Seed::fixed(731))?;
    let zero = scalar!(Real, F64, 0.)?;
    let one = scalar!(Real, F64, 1.)?;
    macro_rules! measure {
        ($name:literal, $ty:ty, $law:expr) => {{
            let mut stream = root.branch($name)?;
            let before = rt.statistics();
            let law = $law;
            let start = Instant::now();
            let mut v: Vector<Real, $ty> =
                Vector::new(axis.clone(), Random(&mut stream, Draw::NEXT, law))?;
            let ns = start.elapsed().as_nanos();
            let check = |v: &Vector<Real, $ty>, stream: &RandomStream, draw| -> Result<f64> {
                let reference = v
                    .result_in(NEW_OBJ)
                    .execute_on(CPU)
                    .sample_from(Random(stream, Draw::at(draw), law))?
                    .finish();
                compare($name, v, &reference)
            };
            let error = check(&v, &stream, 0)?;
            println!("{mode},{},0,{ns},{},{error}", $name, digest(&v)?);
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
                let error = check(&v, &stream, draw)?;
                println!("{mode},{},{draw},{ns},{hash},{error}", $name);
            }
            let stats = rt.statistics().since(&before)?;
            let devices = stats.operations().map(|(_, _, _, r)| r.gpu).sum::<u64>();
            eprintln!("{mode} {} GPU calls including replay {devices}", $name);
            if mode == "gpu" {
                assert!(devices >= 12);
            }
            if !gpu {
                assert_eq!(devices, 0);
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
