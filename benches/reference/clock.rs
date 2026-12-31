//! Separate diagnostic for the timer pair used by SUMMARY on this host.
//! Build with rustc -O. Never subtract these timings from a comparison.
use std::{hint::black_box, time::Instant};

fn main() {
    const REPS: usize = 100_000;
    println!("sample,pairs,wall_ns");
    for sample in 0..=11 {
        let start = Instant::now();
        for _ in 0..REPS {
            let before = Instant::now();
            black_box(before.elapsed());
        }
        println!("{sample},{REPS},{}", start.elapsed().as_nanos());
    }
}
