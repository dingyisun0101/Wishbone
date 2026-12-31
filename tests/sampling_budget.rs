//! A request must never wait for its own temporary allocations.
use wishbone::{Category, Result, prelude::*, random::*, runtime::*};

#[test]
fn cold_failure_cache_eviction_and_recovery() -> Result<()> {
    let config = Runtime::DEFAULT.limit(CPU, threads(1)).execute_on(CPU);
    let rt = config.limit(RAM, bytes(900)).start()?;
    let mut s = RandomStream::new(Seed::fixed(7))?;
    let z = scalar!(Real, F64, 0.)?;
    let law = Uniform(Included(z), Excluded(scalar!(Real, F64, 1.)?));
    let axis = Axis::new(32, None, None)?;
    // Counters with their collision scratch require 768 bytes. The output
    // requires another 256. Each alone fits 900 bytes.
    let err = Vector::<Real, F64>::new(axis.clone(), Random(&mut s, Draw::NEXT, law)).unwrap_err();
    assert_eq!(err.category, Category::Resources);
    assert_eq!(s.describe().cursor, Some(0));
    assert_eq!(rt.memory_usage().0, 0);
    rt.configure(config.limit(RAM, bytes(4096)))?;
    let mut x = Vector::<Real, F64>::new(axis.clone(), Random(&mut s, Draw::NEXT, law))?;
    let id = x.describe().storage.id;
    let previous = x.read_component(Flat(1))?;
    assert_eq!(s.describe().cursor, Some(1));
    assert_eq!(rt.memory_usage().0, 256 + 384);
    // Keep the plan just long enough for the next result to evict it.
    rt.configure(config.limit(RAM, bytes(700)))?;
    let failure = (&mut x)
        .result_in(SAME_OBJ)
        .sample_from(Random(&mut s, Draw::NEXT, law));
    assert!(matches!(failure,Err(ref e) if e.category==Category::Resources));
    assert_eq!(s.describe().cursor, Some(1));
    assert_eq!(x.describe().storage.id, id);
    assert_eq!(x.read_component(Flat(1))?, previous);
    assert_eq!(rt.memory_usage().0, 256);
    rt.configure(config.limit(RAM, bytes(4096)))?;
    (&mut x)
        .result_in(SAME_OBJ)
        .sample_from(Random(&mut s, Draw::NEXT, law))?
        .finish();
    assert_eq!(s.describe().cursor, Some(2));
    assert_eq!(x.describe().storage.id, id);
    let replay: Vector<Real, F64> = Vector::new(axis, Random(&s, Draw::at(1), law))?;
    for i in 1..=32 {
        assert_eq!(x.read_component(Flat(i))?, replay.read_component(Flat(i))?);
    }
    Ok(())
}
