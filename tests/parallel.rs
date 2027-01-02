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
    assert!(owner.resources().resize(CPU, threads(3)).is_err());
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
    owner.configure(cfg.collect(DISABLED))?;
    let before = owner.statistics();
    assert!(owner.resources().resize(CPU, threads(0)).is_err());
    assert_eq!(owner.statistics().since(&before)?.allocations().failures, 0);
    Ok(())
}
