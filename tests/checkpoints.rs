//! In-memory restart using shared dense regions and caller-supplied byte copies.
use wishbone::{
    Category, Result, prelude::*, runtime::*, serialization::region::ImmutableRegion,
    serialization::*,
};
type Positions = Family<Vector<Real, F64>>;
fn step(r: &mut Positions, v: &Positions, dt: &Scalar<Real, F64>) -> Result<()> {
    let dr = v.result_in(NEW_OBJ).scalar_multiplication(dt)?.finish();
    r.result_in(SAME_OBJ)
        .componentwise_addition(&dr, Pairing::ALIGNED)?
        .finish();
    Ok(())
}
#[test]
fn checkpoint_and_restart() -> Result<()> {
    let runtime = Runtime::setup(RuntimeConfig::default())?;
    let p = IndexSet::new(["A", "B"])?;
    let ab = Axis::new(2, Some((&p, p.members().to_vec())), Some("particle"))?;
    let ba = Axis::new(
        2,
        Some((&p, p.members().iter().rev().cloned().collect())),
        Some("particle"),
    )?;
    let xyz = Axis::new(3, None, Some("component"))?;
    let (z, a, b, c, d, e, f, g, h, m) = (
        scalar!(Real, F64, 0.0)?,
        scalar!(Real, F64, 1.0)?,
        scalar!(Real, F64, 2.0)?,
        scalar!(Real, F64, 3.0)?,
        scalar!(Real, F64, 4.0)?,
        scalar!(Real, F64, 5.0)?,
        scalar!(Real, F64, 6.0)?,
        scalar!(Real, F64, 8.0)?,
        scalar!(Real, F64, 10.0)?,
        scalar!(Real, F64, -2.0)?,
    );
    let mut r: Positions = Family::new(ab, xyz.clone(), Values([a, b, c, d, e, f]))?;
    let v: Positions = Family::new(ba, xyz, Values([z, m, d, b, z, m]))?;
    let dt = scalar!(Real, F64, 0.5)?;
    step(&mut r, &v, &dt)?;
    let capture = |r: &Positions| {
        Dataset::new(
            [("r", r as &dyn Capture), ("v", &v), ("dt", &dt)],
            Metadata::new(),
        )?
        .serialize(Purpose::CHECKPOINT)
    };
    let snapshot = capture(&r)?;
    let original = snapshot.parts();
    let again = Dataset::new([("r", &r), ("v", &v), ("dt", &dt)], Metadata::new())?
        .serialize((Purpose::CHECKPOINT, &snapshot))?;
    assert!(original.regions["r"].shares_storage(&again.parts().regions["r"]));
    assert_eq!(snapshot.verify(Roots::ALL)?.objects, 3);
    assert_eq!(snapshot.verify(Roots::Named(&["dt"]))?.bytes, 8);
    step(&mut r, &v, &dt)?;
    assert_eq!(
        r.into_tensor().into_storage().0.iter().collect::<Vec<_>>(),
        [c, b, a, d, c, h]
    );
    let mut external = original.clone();
    for region in external.regions.values_mut() {
        *region = ImmutableRegion::new(region.bytes().to_vec());
    }
    let reassembled = Snapshot::from_parts(external)?;
    for src in [&snapshot, &reassembled] {
        let mut restored = src.deserialize(Roots::ALL, Restore::WORKING)?;
        assert!(restored.take::<Tensor<Real, F32, 2>>("r").is_err());
        let mut r = restored.take::<Positions>("r")?;
        let v = restored.get::<Positions>("v")?;
        let dt = restored.get::<Scalar<Real, F64>>("dt")?;
        let rb = r.describe().axes[0].describe().1.unwrap()[1].clone();
        assert_eq!(rb, v.describe().axes[0].describe().1.unwrap()[0]);
        assert_eq!(r.read_component(Flat(6))?, g);
        step(&mut r, v, dt)?;
        assert_eq!(
            r.into_tensor().into_storage().0.iter().collect::<Vec<_>>(),
            [c, b, a, d, c, h]
        );
    }
    let mut read = snapshot.deserialize(Roots::Named(&["r"]), Restore::READ)?;
    assert_eq!(
        read.take::<Positions>("r").unwrap_err().category,
        Category::Access
    );
    assert_eq!(read.get::<Positions>("r")?.read_component(Flat(1))?, b);
    let mut private = snapshot
        .deserialize(Roots::ALL, Restore::WORKING)?
        .take::<Positions>("r")?;
    private.write_component(Flat(1), h)?;
    assert_eq!(read.get::<Positions>("r")?.read_component(Flat(1))?, b);
    runtime.configure(RuntimeConfig {
        collection: Collection::DISABLED,
        ..Default::default()
    })?;
    let mut damaged = snapshot.parts();
    let mut bad = damaged.regions["r"].bytes().to_vec();
    bad[0] ^= 1;
    damaged
        .regions
        .insert("r".into(), ImmutableRegion::new(bad));
    assert_eq!(
        Snapshot::from_parts(damaged).unwrap_err().category,
        Category::Integrity
    );
    let mut missing = snapshot.parts();
    missing.regions.remove("r");
    assert_eq!(Snapshot::from_parts(missing).unwrap_err().detail, "r");
    let mut mismatch = snapshot.parts();
    mismatch.digest[0] ^= 1;
    assert_eq!(
        Snapshot::from_parts(mismatch).unwrap_err().category,
        Category::Integrity
    );
    Ok(())
}
