//! Functional device checks. Run alone with --ignored on a CUDA host.
#![cfg(all(feature = "cuda", feature = "realtime"))]
#[path = "fixtures/heap.rs"]
mod heap;
use heap::no_heap;
use std::time::{Duration, Instant};
use wishbone::{Category, Reason, discrete::Boundary, prelude::*, realtime::*, runtime::*};

fn axis(n: usize) -> Axis {
    Axis::new(n, None)
}

#[test]
#[ignore = "requires CUDA hardware with SM partition support"]
fn prepared_device_steps() -> Result<(), Box<dyn std::error::Error>> {
    let rt = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .limit(RAM, mib(512))
        .limit(GPU, devices(1))
        .limit(GPU, percent(70))
        .limit(VRAM, per_device(mib(32)))
        .start()?;
    let card = rt.gpu_usage()?[0];
    assert!(card.units * 100 <= card.device.units() * 70);
    let current = || rt.gpu_usage().unwrap()[0].allocated;
    let a = scalar!(Real, F64, 1.);
    let b = scalar!(Real, F64, 2.);
    let z = scalar!(Real, F64, 0.);
    let target = Execution::device(card.device);
    compare_stencils(target)?;
    let mut field = Tensor::new([axis(2), axis(2)], Values([a, b, b, z]))?;
    let id = field.describe().storage.id;
    let mut step = (&mut field)
        .result_in(SAME_OBJ)
        .execute_on(target)
        .prepare_realtime()?
        .map(|x| x.scalar_addition(&a).scalar_division(x))?;
    let live = current();
    assert!(live >= 2 * 4 * 8);
    assert_eq!(step.try_complete(), Err(StepError::NoSubmission));
    assert_eq!(
        no_heap(|| step.execute()),
        Err(StepError::Arithmetic {
            coordinate: [2, 2],
            reason: Reason::DivisionByZero
        })
    );
    assert_eq!(no_heap(|| step.read_component(Canonical([1, 1]))), Ok(a));
    no_heap(|| step.write_component(Canonical([2, 2]), a))?;
    no_heap(|| step.submit())?;
    assert_eq!(no_heap(|| step.submit()), Err(StepError::Busy));
    assert_eq!(no_heap(|| step.execute()), Err(StepError::Busy));
    assert_eq!(step.read_component(Canonical([1, 1])), Err(StepError::Busy));
    assert_eq!(
        step.write_component(Canonical([1, 1]), b),
        Err(StepError::Busy)
    );
    let deadline = Instant::now() + Duration::from_secs(5);
    while no_heap(|| step.try_complete())? == Pending {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(step.try_complete(), Err(StepError::NoSubmission));
    assert_eq!(step.read_component(Canonical([2, 2]))?, b);
    assert_eq!(
        step.read_component(Canonical([1, 2]))?,
        scalar!(Real, F64, 1.5)
    );
    assert_eq!(
        step.statistics(),
        StepStatistics {
            completed: 1,
            failed: 1,
            busy: 2
        }
    );
    no_heap(|| step.execute())?;
    assert_eq!(
        step.read_component(Canonical([1, 1]))?,
        scalar!(Real, F64, 1.5)
    );
    assert_eq!(current(), live);
    step.finish();
    assert_eq!(field.describe().storage.id, id);
    assert_eq!(current(), card.allocated);

    let mut samples = Tensor::new([axis(5)], Values([a, b, z, b, a]))?;
    let at = Canonical([3]);
    let mut step = (&mut samples)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .stencil([Boundary::PRESERVE], |x| {
            x.offset([-1]).scalar_addition(x.offset([1]))
        })?
        .observe_components([at])?;
    assert_eq!(
        step.read_component(Canonical([2])),
        Err(StepError::Unobserved([2]))
    );
    no_heap(|| step.execute())?;
    assert_eq!(step.read_component(at)?, scalar!(Real, F64, 4.));
    step.write_component(Canonical([2]), b)?;
    no_heap(|| step.submit())?;
    let deadline = Instant::now() + Duration::from_secs(5);
    while no_heap(|| step.try_complete())? == Pending {
        assert!(Instant::now() < deadline);
        std::thread::yield_now();
    }
    assert_eq!(step.read_component(at)?, scalar!(Real, F64, 3.));
    step.write_component(Canonical([1]), b)?;
    let out = step.finish()?;
    assert_eq!(out.read_component(Flat(1))?, b);
    assert_eq!(out.read_component(Flat(2))?, scalar!(Real, F64, 5.));
    assert_eq!(out.read_component(Flat(3))?, scalar!(Real, F64, 3.));
    assert_eq!(current(), card.allocated);
    let mut discard = (&mut samples)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|x| x.additive_inverse())?
        .observe_components([])?;
    discard.execute()?;
    drop(discard);
    assert_eq!(samples.read_component(Flat(1))?, b);

    // An arithmetic error outside the observed set must reject the entire
    // step. A later correction must use the previous device generation.
    let mut repaired = Tensor::new([axis(2)], Values([b, a]))?;
    let mut selected = (&mut repaired)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|x| x.scalar_addition(&a).scalar_division(x))?
        .observe_components([Canonical([1])])?;
    selected.execute()?;
    let saved = selected.read_component(Canonical([1]))?;
    assert_eq!(saved, scalar!(Real, F64, 1.5));
    selected.write_component(Canonical([2]), z)?;
    assert_eq!(
        no_heap(|| selected.execute()),
        Err(StepError::Arithmetic {
            reason: Reason::DivisionByZero,
            coordinate: [2],
        })
    );
    assert_eq!(selected.read_component(Canonical([1]))?, saved);
    selected.write_component(Canonical([2]), a)?;
    selected.execute()?;
    assert_eq!(selected.statistics().completed, 2);
    assert_eq!(selected.statistics().failed, 1);
    assert_eq!(selected.finish()?.read_component(Flat(2))?, b);

    // A status-only session can still publish the entire updated tensor.
    let mut status = (&samples)
        .result_in(NEW_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|x| x.additive_inverse())?
        .observe_components([])?;
    status.submit()?;
    assert_eq!(
        status.finish()?.read_component(Flat(1))?,
        scalar!(Real, F64, -2.)
    );
    assert_eq!(current(), card.allocated);

    let c = scalar!(Complex, F32, 1., 2.);
    let signal = Tensor::new([axis(3)], Fill(c))?;
    let kernel = Tensor::new([axis(3)], Fill(scalar!(Complex, F32, 1., 0.)))?;
    let mut transform = (&signal)
        .result_in(NEW_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .convolution(&kernel, [(1, Boundary::ZERO)])?;
    transform.execute()?;
    let result = transform.finish();
    assert_eq!(
        result.read_component(Flat(2))?,
        scalar!(Complex, F32, 3., 6.)
    );
    assert_ne!(signal.describe().storage.id, result.describe().storage.id);
    assert_eq!(signal.read_component(Flat(1))?, c);
    let mut outstanding = (&mut samples)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|x| x.additive_inverse())?;
    outstanding.submit()?;
    drop(outstanding);
    assert_eq!(samples.read_component(Flat(1))?, b);
    assert_eq!(current(), card.allocated);
    // Large sparse input changes and selected downloads on both axes.
    let complex = scalar!(Complex, F64, 2., 3.);
    let mut large = Tensor::new([axis(65), axis(129)], Fill(complex))?;
    let first = Canonical([1, 1]);
    let last = Canonical([65, 129]);
    let adjacent = Canonical([65, 128]);
    let mut sample = (&mut large)
        .result_in(SAME_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|v| v.complex_conjugate())?
        .observe_components([last, first, adjacent])?;
    sample.write_component(first, scalar!(Complex, F64, 1., 1.))?;
    sample.write_component(last, scalar!(Complex, F64, 4., 4.))?;
    sample.submit()?;
    let large = sample.finish()?;
    assert_eq!(large.read_component(first)?, scalar!(Complex, F64, 1., -1.));
    assert_eq!(large.read_component(last)?, scalar!(Complex, F64, 4., -4.));
    assert_eq!(
        large.read_component(adjacent)?,
        scalar!(Complex, F64, 2., -3.)
    );
    let mut plan = (&samples)
        .result_in(NEW_OBJ)
        .execute_on(CPU)
        .prepare_realtime()?
        .map(|x| x)?;
    assert_eq!(plan.submit(), Err(StepError::RequiresGpu));
    assert_eq!(plan.try_complete(), Err(StepError::RequiresGpu));
    assert!(plan.observe_components([Canonical([1])]).is_err());
    let invalid = (&samples)
        .result_in(NEW_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|x| x)?;
    assert_eq!(
        invalid.observe_components([at, at]).err().unwrap().reason,
        Reason::Duplicate
    );
    let x = Tensor::new([axis(1)], Fill(scalar!(Real, F32, 0.)))?;
    let mut bad = (&x)
        .result_in(NEW_OBJ)
        .execute_on(GPU)
        .prepare_realtime()?
        .map(|x| x.scalar_multiplication(&scalar!(Real, F32, f32::INFINITY)))?
        .observe_components([Canonical([1])])?;
    bad.submit()?;
    assert_eq!(
        bad.finish().err(),
        Some(StepError::Arithmetic {
            reason: Reason::UndefinedProduct,
            coordinate: [1]
        })
    );
    assert_eq!(current(), card.allocated);
    let mut huge = Tensor::new([axis(2_200_000)], Fill(a))?;
    let before = huge.describe();
    assert_eq!(
        (&mut huge)
            .result_in(SAME_OBJ)
            .execute_on(GPU)
            .prepare_realtime()?
            .map(|s| s)
            .err()
            .unwrap()
            .category,
        Category::Resources
    );
    assert_eq!(huge.describe().storage.layout, before.storage.layout);
    assert_eq!(current(), card.allocated);
    Ok(())
}

fn compare_stencils(target: Execution) -> Result<(), Box<dyn std::error::Error>> {
    use wishbone::serialization::{Dataset, Metadata, Purpose};
    let input = Tensor::new([axis(257)], Fill(scalar!(Real, F64, 0.)))?;
    let half = scalar!(Real, F64, 0.5);
    let prepare = |place| {
        (&input)
            .result_in(NEW_OBJ)
            .execute_on(place)
            .prepare_realtime()?
            .stencil([Boundary::PRESERVE], |x| {
                x.offset([-1])
                    .scalar_addition(x.offset([1]))
                    .scalar_multiplication(&half)
            })
    };
    let mut cpu = prepare(Execution::Cpu)?;
    let probes = [Canonical([2]), Canonical([5]), Canonical([33])];
    let mut device = prepare(target)?.observe_components(probes)?;
    for i in 0..96 {
        let forcing = scalar!(Real, F64, f64::from((13 * i) % 17));
        cpu.write_component(Canonical([1]), forcing)?;
        device.write_component(Canonical([1]), forcing)?;
        cpu.execute()?;
        device.execute()?;
        for probe in probes {
            assert_eq!(cpu.read_component(probe)?, device.read_component(probe)?);
        }
    }
    let (host, gpu) = (cpu.finish(), device.finish()?);
    let parts = Dataset::new([("cpu", &host), ("gpu", &gpu)], Metadata::new())?
        .serialize(Purpose::CHECKPOINT)?
        .parts();
    assert_eq!(parts.regions["cpu"].bytes(), parts.regions["gpu"].bytes());
    Ok(())
}
