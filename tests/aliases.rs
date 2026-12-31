//! Equal data and two names for a single object have different ownership semantics.
use sha2::{Digest, Sha256};
use wishbone::{Category, Result, prelude::*, runtime::*, serialization::*};

#[test]
fn repeated_roots_share_one_checked_binding() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    type T = Tensor<Real, I32, 1>;
    let v = scalar!(Real, I32, 4)?;
    let t = T::new([Axis::new(2, None, None)?], Values([v, v]))?;
    let copy = (&t).result_in(NEW_OBJ).copy()?.finish();
    let snapshot = Dataset::new(
        [("x", &t), ("position", &t), ("copy", &copy)],
        Metadata::new(),
    )?
    .serialize(Purpose::CHECKPOINT)?;
    let info = snapshot.describe();
    assert_eq!(info.roots.len(), 3);
    assert_eq!(info.roots["x"].region, info.roots["position"].region);
    assert_ne!(info.roots["x"].region, info.roots["copy"].region);
    assert_eq!(snapshot.parts().regions.len(), 2);
    let mut bad = snapshot.parts();
    let mut raw = String::from_utf8(bad.manifest.to_vec()).unwrap();
    raw = raw.replace("\"x\":\"position\"", "\"x\":\"x\"");
    bad.manifest = raw.into_bytes().into();
    bad.digest = Sha256::digest(&bad.manifest).into();
    assert_eq!(
        Snapshot::from_parts(bad).unwrap_err().category,
        Category::Format
    );
    let snapshot = Snapshot::from_parts(snapshot.parts())?;
    let stats = snapshot.verify(Roots::Named(&["x", "position"]))?;
    assert_eq!((stats.objects, stats.regions, stats.bytes), (1, 1, 8));
    let partial = Snapshot::from_parts((snapshot.parts(), Roots::Named(&["x"])))?;
    assert_eq!(partial.parts().regions.len(), 1);
    assert_eq!(partial.verify(Roots::Named(&["position"]))?.regions, 1);
    let read = snapshot.deserialize(Roots::Named(&["x"]), Restore::READ)?;
    assert_eq!(read.get::<T>("x")?.read_component(Flat(2))?, v);
    assert!(read.get::<T>("position").is_err());
    let mut work = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
    assert!(std::ptr::eq(
        work.get::<T>("x")?,
        work.get::<T>("position")?
    ));
    assert!(!std::ptr::eq(work.get::<T>("x")?, work.get::<T>("copy")?));
    assert!(work.take::<Vector<Real, I32>>("x").is_err());
    let mut extracted = work.take::<T>("position")?;
    assert!(work.get::<T>("position").is_err());
    assert!(work.take::<T>("x").is_err());
    extracted.write_component(Flat(1), scalar!(Real, I32, 6)?)?;
    assert_eq!(work.get::<T>("copy")?.read_component(Flat(1))?, v);
    assert_eq!(read.get::<T>("x")?.read_component(Flat(1))?, v);
    Ok(())
}
