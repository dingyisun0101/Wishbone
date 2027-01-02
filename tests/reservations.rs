//! A denied numerical reservation must precede the allocation itself.
#[path = "fixtures/heap.rs"]
mod heap;
use wishbone::{
    Category, Result,
    prelude::*,
    runtime::*,
    serialization::*,
    storage::{Exceptions, Storage},
};

#[test]
fn retained_regions_and_private_copies() -> Result<()> {
    let rt = Runtime::DEFAULT.limit(RAM, bytes(8192)).start()?;
    let a = scalar!(Real, F64, 1.);
    let z = scalar!(Real, F64, 0.);
    let mut x = Tensor::new([Axis::new(1024, None)], Values(vec![a; 1024]))?;
    let snapshot = Dataset::new([("x", &x)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    let denied = heap::no_allocation_of_size(8192, || x.write_component(Flat(1), z));
    assert_eq!(denied.unwrap_err().category, Category::Resources);
    assert_eq!(x.read_component(Flat(1))?, a);
    let denied = heap::no_allocation_of_size(8192, || {
        (&mut x)
            .result_in(SAME_OBJ)
            .scalar_multiplication(&a)
            .map(|v| v.finish())
    });
    assert!(matches!(denied,Err(e) if e.category == Category::Resources));
    let denied = heap::no_allocation_of_size(8192, || (&x).result_in(NEW_OBJ).copy());
    assert!(matches!(denied,Err(e) if e.category == Category::Resources));
    assert_eq!(x.read_component(Flat(1024))?, a);
    drop(snapshot);
    drop(x);
    let configure = |n| rt.configure(Runtime::DEFAULT.limit(RAM, bytes(n)));
    configure(384)?;
    let sparse = Storage::new(4096, Exceptions(z, (1..=16).map(|i| (i, a)).collect()))?;
    let capture =
        || Dataset::new([("s", &sparse)], Metadata::new())?.serialize(Purpose::CHECKPOINT);
    let denied = heap::no_allocation_of_size(264, capture);
    assert!(matches!(denied,Err(e) if e.category == Category::Resources));
    assert_eq!(rt.memory_usage().0, 256);
    configure(520)?;
    let snap = capture()?;
    assert_eq!(rt.memory_usage().0, 520);
    let held = snap.parts().regions["s"].clone();
    drop(snap);
    drop(sparse);
    assert_eq!(rt.memory_usage().0, 264);
    drop(held);
    assert_eq!(rt.memory_usage().0, 0);
    Ok(())
}
