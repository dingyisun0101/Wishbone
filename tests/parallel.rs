//! Scheduling, completion ordering, allocation accounting and nesting share one grant.
use std::sync::{Arc, Barrier};
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn independent_work_and_resizing() -> Result<()> {
    let cfg = Runtime::DEFAULT
        .limit(CPU, threads(2))
        .log_from(IMPORTANT)
        .collect(TRACE);
    let owner = cfg.start()?;
    let start = owner.statistics();
    assert!(parallel::map(std::iter::empty::<usize>(), Ok)?.is_empty());
    let gate = Arc::new(Barrier::new(2));
    let inside = gate.clone();
    let worker = std::thread::spawn(move || {
        parallel::join(
            || {
                inside.wait();
                inside.wait();
                Ok(10)
            },
            || Ok(20),
        )
    });
    gate.wait();
    let change = owner.resources().resize(CPU, threads(1))?;
    assert_eq!(Runtime::current()?.resources().limit, 1);
    assert!(!change.is_complete());
    assert!(owner.resources().resize(CPU, threads(2)).is_err());
    gate.wait();
    change.wait()?;
    assert_eq!(worker.join().unwrap()?, (10, 20));
    assert!(change.is_complete());
    // One formula builder, one logical request, automatic numerical dispatch.
    let measured = cfg.log_from(NORMAL).bitwise(true);
    owner.configure(measured)?;
    let n = 131_072;
    let one = scalar!(Real, F64, 1.0);
    let x = Tensor::new([Axis::new(n, None)], Values(vec![one; n]))?;
    let calculate = |width| -> Result<_> {
        let before = owner.statistics();
        let mut builds = 0;
        let out = (&x)
            .result_in(NEW_OBJ)
            .map(|v| {
                builds += 1;
                v.scalar_division(&one)
            })?
            .finish();
        assert_eq!(builds, 1);
        let stats = owner.statistics().since(&before)?;
        let event = stats
            .events()
            .find(|e| e.operation == "map")
            .expect("map event");
        assert_eq!(event.parallel, width > 1);
        assert!((1..=width).contains(&event.workers));
        Ok(out)
    };
    let serial = calculate(1)?;
    let mut states = [0; 5];
    let errors = parallel::map(&mut states, |state| {
        *state += 1;
        Ok((&scalar!(Real, I8, 127))
            .result_in(NEW_OBJ)
            .scalar_addition(&scalar!(Real, I8, 1))?
            .finish())
    })
    .unwrap_err();
    assert_eq!(states, [1; 5]);
    assert_eq!(
        errors.branches.iter().map(|(i, _)| *i).collect::<Vec<_>>(),
        [1, 2, 3, 4, 5]
    );
    owner.resources().resize(CPU, threads(2))?.wait()?;
    let distributed = calculate(2)?;
    owner.configure(cfg)?;
    for i in 1..=n {
        assert_eq!(
            serial.read_component(Flat(i))?.native().to_bits(),
            distributed.read_component(Flat(i))?.native().to_bits()
        );
    }
    let rejected = owner.resources().resize(CPU, threads(3)).unwrap_err();
    assert_eq!(rejected.operation, "resize");
    assert_eq!(rejected.reason, wishbone::Reason::Capacity);
    let delta = owner.statistics().since(&start)?;
    assert_eq!(delta.allocations().changes, 2);
    assert_eq!(delta.allocations().failures, 2);
    assert_eq!(delta.allocation_events().count(), 4);
    for e in delta.allocation_events() {
        assert!(e.completed_at >= e.requested_at);
        assert_eq!(e.failure.is_some(), e.severity == CRITICAL);
    }
    let pair = Barrier::new(2);
    let (a, b) = parallel::join(
        || {
            pair.wait();
            parallel::map(0..8, |i| Ok(i * i))
        },
        || {
            pair.wait();
            Ok('b')
        },
    )?;
    assert_eq!(a, [0, 1, 4, 9, 16, 25, 36, 49]);
    assert_eq!(b, 'b');
    use wishbone::analysis::{Fourier, Normalization};
    let samples = Axis::new(4096, None);
    let plan = Fourier::<F64>::new(&samples, Normalization::Inverse)?;
    let input = Vector::new(samples, Fill(scalar!(Real, F64, 1.0)))?;
    let root = random::RandomStream::new(
        random::generator::Generator::INDEXED_SPLITMIX64.seeded(random::Seed::fixed(17)),
    )?;
    let stream = root.indexed(2, 3)?;
    let outputs = parallel::map(0..16, |i| {
        let spectrum = (&input)
            .result_in(NEW_OBJ)
            .real_fourier_transform(&plan)?
            .finish();
        let real = (&spectrum)
            .result_in(NEW_OBJ)
            .inverse_real_fourier_transform(&plan)?
            .finish();
        assert_eq!(real.read_component(Flat(1))?, scalar!(Real, F64, 1.0));
        stream.with_words(|words| Ok(words.word(random::Component(i, 1, 0))))
    })?;
    for (i, word) in (0..16).zip(outputs) {
        assert_eq!(word, stream.word(random::Component(i, 1, 0))?);
    }
    let failures = parallel::join(
        || owner.resources().resize(CPU, threads(0)),
        || owner.resources().resize(CPU, threads(3)),
    )
    .unwrap_err();
    assert_eq!(failures.branches.len(), 2);
    owner.configure(cfg.log_from(CRITICAL))?;
    let before = owner.statistics();
    owner.resources().resize(CPU, threads(1))?.wait()?;
    let delta = owner.statistics().since(&before)?;
    assert_eq!(delta.allocations().changes, 0);
    owner.configure(cfg.log_from(IMPORTANT).trace_capacity(1))?;
    let before = owner.statistics();
    owner.resources().resize(CPU, threads(2))?.wait()?;
    let invalid = owner.resources().resize(CPU, threads(0)).unwrap_err();
    assert_eq!(invalid.operation, "resize");
    let interval = owner.statistics().since(&before)?;
    assert_eq!(interval.allocations().dropped, 1);
    assert_eq!(
        interval.allocation_events().next().unwrap().failure,
        Some(wishbone::Reason::InvalidPolicy)
    );
    owner.configure(cfg.collect(DISABLED))?;
    let before = owner.statistics();
    assert!(owner.resources().resize(CPU, threads(0)).is_err());
    assert_eq!(owner.statistics().since(&before)?.allocations().failures, 0);
    Ok(())
}
