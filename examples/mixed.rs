//! Rotate a family of vectors on the GPU, then multiply by one half on the CPU.
//! Run with `cargo run --release --features cuda --example mixed`.
use wishbone::{Result, prelude::*, runtime::*};

fn main() -> Result<()> {
    let runtime = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(AUTOMATIC)
        .limit(CPU, threads(4))
        .limit(RAM, gib(2))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(gib(1)))
        .collect(TRACE)
        .start()?;
    let gpu = runtime.gpu_usage()?[0];
    println!(
        "Using up to {} CPU threads and {} GPU units",
        runtime.cpu_threads(),
        gpu.units
    );

    let xyz = Axis::new(3, None, Some("component"))?;
    let count = 32_771;
    let zero = scalar!(Real, F64, 0.0)?;
    let one = scalar!(Real, F64, 1.0)?;
    let two = scalar!(Real, F64, 2.0)?;
    let minus_one = scalar!(Real, F64, -1.0)?;
    let half = scalar!(Real, F64, 0.5)?;
    // A quarter turn about the positive z axis maps (x,y,z) to (-y,x,z).
    let rotation = Matrix::new(
        xyz.clone(),
        xyz.clone(),
        Values([zero, minus_one, zero, one, zero, zero, zero, zero, one]),
        Property::GENERAL,
    )?;
    let vectors: Family<Vector<Real, F64>> = Family::new(
        Axis::new(count, None, Some("particle"))?,
        xyz,
        Values([one, two, zero].repeat(count)),
    )?;

    for pass in 1..=2 {
        let before = runtime.statistics();
        let rotated = (&vectors)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .matrix_vector_product(&rotation, Pairing::ALIGNED)?
            .execute_on(CPU)
            .scalar_multiplication(&half)?
            .finish();
        let step = runtime.statistics().since(&before)?;
        for event in step.events() {
            let processor = if event.device.is_some() { "GPU" } else { "CPU" };
            println!(
                "Pass {pass}  {} on {processor}  {} bytes uploaded  {} bytes downloaded",
                event.operation, event.upload_bytes, event.download_bytes
            );
        }
        let product = step
            .events()
            .find(|e| e.operation == "matrix_vector_product")
            .unwrap();
        let multiplication = step
            .events()
            .find(|e| e.operation == "scalar_multiplication")
            .unwrap();
        assert!(product.device.is_some() && multiplication.device.is_none());
        for (i, expected) in [minus_one, half, zero].into_iter().enumerate() {
            assert_eq!(rotated.read_component(Canonical([count, i + 1]))?, expected);
        }
    }
    assert_eq!(vectors.read_component(Canonical([count, 1]))?, one);
    Ok(())
}
