#[path = "../tests/scenarios/mod.rs"]
mod scenarios;
use std::{hint::black_box, time::Instant};
use wishbone::{Result, prelude::*};
fn main() -> Result<()> {
    Runtime::DEFAULT.start()?;
    println!("scenario,repeats,median_ns,min_ns,max_ns");
    for (name, scenario) in [
        ("mechanics", scenarios::mechanical as fn() -> Result<()>),
        ("integrators", scenarios::integrators),
        ("fields", scenarios::fields),
        ("stochastic", scenarios::stochastic),
        ("network", scenarios::network),
        ("discrete", scenarios::discrete),
    ] {
        scenario()?;
        let mut samples = [0; 11];
        for t in &mut samples {
            let start = Instant::now();
            black_box(scenario())?;
            *t = start.elapsed().as_nanos();
        }
        samples.sort_unstable();
        println!("{name},11,{},{},{}", samples[5], samples[0], samples[10]);
    }
    Ok(())
}
