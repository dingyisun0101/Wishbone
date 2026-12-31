//! Run as a separate executable in a clean copy of the specified PiP revision.
use physics_in_parallel::rng::{IndexedRng, ResolvedRng, RngMethod};
use std::{
    fs::File,
    io::{BufWriter, Write},
    time::Instant,
};

fn main() -> std::io::Result<()> {
    let mut out = BufWriter::new(File::create(std::env::args().nth(1).unwrap())?);
    let n = 8193;
    let steps = 65;
    let rng = IndexedRng::new(ResolvedRng::new(731, RngMethod::IndexedSplitMix64)).unwrap();
    let mut x: Vec<f64> = (0..n).map(|i| (i % 37) as f64 / 64.).collect();
    let mut next = x.clone();
    for step in 0..steps {
        let now = Instant::now();
        next.copy_from_slice(&x);
        for i in 0..n {
            let j = (i + 1) % n;
            let diff = (x[i] - x[j]) * (-0.25);
            next[i] += diff;
            next[j] -= diff;
        }
        println!("direct,ring,{step},{}", now.elapsed().as_nanos());
        for v in &next {
            out.write_all(&v.to_le_bytes())?
        }
        std::mem::swap(&mut x, &mut next);
    }
    for step in 0..steps {
        let now = Instant::now();
        for (i, v) in x.iter_mut().enumerate() {
            let u = rng.unit_f64(step, 43, i as u64, 0, 0);
            *v = (*v + u) * 0.5;
        }
        println!("pip,stochastic,{step},{}", now.elapsed().as_nanos());
        for v in &x {
            out.write_all(&v.to_le_bytes())?
        }
    }
    out.flush()
}
