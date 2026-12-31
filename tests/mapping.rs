//! Mathematical indices remain meaningful through selection, reshape and independent copies.
use wishbone::{
    Reason, Result,
    indexing::mapping::{Indexer, Mapped, Mapping},
    prelude::*,
    runtime::*,
    serialization::*,
};
#[test]
fn composed_positions_and_original_identities() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    let particles = IndexSet::new(["A", "B", "C"])?;
    let components = IndexSet::new(["x", "y", "z"])?;
    let p = Axis::new(
        3,
        Some((&particles, particles.members().to_vec())),
        Some("particle"),
    )?;
    let c = Axis::new(
        3,
        Some((&components, components.members().to_vec())),
        Some("component"),
    )?;
    let zero = scalar!(Real, I16, 0)?;
    let one = scalar!(Real, I16, 1)?;
    let ay = [particles.index("A")?, components.index("y")?];
    let by = [particles.index("B")?, components.index("y")?];
    let mut t = Tensor::new([p.clone(), c.clone()], Fill(zero))?;
    t.write_component(ByIndex(ay.each_ref()), one)?;
    let select = Selection([AxisSelection::members([3, 1]), AxisSelection::ALL]);
    let shape = [Axis::new(3, None, None)?, Axis::new(2, None, None)?];
    let rows = t.borrow_slice::<View<'_, _, _, 2>>(select.clone(), Access::READ)?;
    let v = rows.reshape(shape.clone(), Access::READ)?;
    let map = v.indexer(["particle", "component"])?;
    assert_eq!(map.resolve(ay.clone())?, [3, 1]);
    assert_eq!(map.inverse([3, 1])?, ay);
    assert_eq!(map.resolve(by).unwrap_err().reason, Reason::Missing);
    assert_eq!(v.read_component(Mapped(&map, ay.each_ref()))?, one);
    let other = t.borrow_slice::<View<'_, _, _, 2>>(
        Selection([AxisSelection::members([1, 3]), AxisSelection::ALL]),
        Access::READ,
    )?;
    let other = other.reshape(shape.clone(), Access::READ)?;
    assert!(other.read_component(Mapped(&map, ay.each_ref())).is_err());
    let copied = (&t)
        .result_in(NEW_OBJ)
        .extract_slice::<Tensor<_, _, 2>>(select)?
        .reshape(shape)?
        .finish();
    let indexer = copied.indexer(["particle", "component"])?;
    assert_eq!(copied.read_component(Mapped(&indexer, ay.each_ref()))?, one);
    let f = copied.flatten(Access::READ)?;
    let original = f.indexer(["component", "particle"])?;
    assert_eq!(original.resolve([ay[1].clone(), ay[0].clone()])?, [5]);
    let reversed = Indexer::new([p.clone()], [c.clone()], Mapping::table([[3], [2], [1]]))?;
    let dest = Axis::new(2, None, None)?;
    let periodic = Indexer::new(
        [c.clone()],
        [dest.clone()],
        |_: [Index; 1], [i]: [usize; 1]| Ok([(i - 1) % 2 + 1]),
    )?;
    assert_eq!(periodic.inverse([1]).unwrap_err().reason, Reason::Duplicate);
    assert_eq!(periodic.inverse([2])?, [components.index("y")?]);
    let composed = reversed.compose(&periodic)?;
    assert_eq!(composed.resolve([particles.index("C")?])?, [1]);
    assert!(!composed.describe().2);
    assert!(reversed.compose(&reversed).is_err());
    assert!(Indexer::new([p], [dest], Mapping::table([[1], [2], [3]])).is_err());
    let saved = Dataset::new(
        [("copy", &copied), ("view", &v), ("original", &t)],
        Metadata::new(),
    )?
    .serialize(Purpose::CHECKPOINT)?;
    let restored = Snapshot::from_parts(saved.parts())?.deserialize(Roots::ALL, Restore::READ)?;
    let original = restored.get::<Tensor<Real, I16, 2>>("original")?;
    let restored_ay = original.indexer([1, 2])?.inverse([1, 2])?;
    for name in ["view", "copy"] {
        let data = restored.get::<Tensor<Real, I16, 2>>(name)?;
        let idx = data.indexer(["particle", "component"])?;
        assert_eq!(idx.resolve(restored_ay.clone())?, [3, 1]);
        assert_eq!(
            data.read_component(Mapped(&idx, restored_ay.each_ref()))?,
            one
        );
    }
    let objects = Dataset::new(
        [
            ("p", &particles as &dyn Capture),
            ("a", &ay[0]),
            ("c", &c),
            ("y", &ay[1]),
            ("data", &copied),
            ("indexer", &indexer),
            ("periodic", &periodic),
            ("empty", &IndexSet::new(Vec::<i64>::new())?),
        ],
        Metadata::new(),
    )?
    .serialize(Purpose::ARCHIVE)?;
    let roots = Snapshot::from_parts(objects.parts())?.deserialize(Roots::ALL, Restore::READ)?;
    let set = roots.get::<IndexSet>("p")?;
    let a = roots.get::<Index>("a")?;
    assert_eq!(*a, set.index("A")?);
    let y = roots.get::<Index>("y")?;
    assert_eq!(y, &roots.get::<Axis>("c")?.describe().1.unwrap()[1]);
    let idx = roots.get::<Indexer<2>>("indexer")?;
    let data = roots.get::<Tensor<Real, I16, 2>>("data")?;
    assert_eq!(data.read_component(Mapped(idx, [a, y]))?, one);
    assert!(roots.get::<Indexer<2>>("periodic").is_err());
    assert_eq!(
        roots
            .get::<Indexer<1>>("periodic")?
            .inverse([1])
            .unwrap_err()
            .reason,
        Reason::Duplicate
    );
    assert!(roots.get::<IndexSet>("empty")?.members().is_empty());
    let direct = t.indexer([2, 1])?;
    assert_eq!(direct.resolve([ay[1].clone(), ay[0].clone()])?, [1, 2]);
    Ok(())
}
