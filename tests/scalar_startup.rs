//! One process moves from ordinary local values to managed numerical requests.
use wishbone::{
    Reason, Result,
    analysis::{Grid, Nodes},
    graph::AttributeKey,
    indexing::mapping::{Indexer, Mapping},
    prelude::*,
    random::{RandomStream, Seed},
    runtime::*,
    spatial::Cartesian,
};
use zerocopy::IntoBytes;

#[test]
fn typed_inputs_and_scalar_execution_across_startup() -> Result<()> {
    let mut readings = [3.0_f64, 4.0].into_iter();
    let z: Scalar<Complex, F64> = scalar!(
        Complex,
        F64,
        readings.next().unwrap(),
        readings.next().unwrap()
    );
    let [x, y] = z.components();
    assert_eq!(x, scalar!(Real, F64, 3.0));
    assert_eq!(y, scalar!(Real, F64, 4.0));
    let assembled: Scalar<Complex, F64> = Scalar::new([x, y]);
    assert_eq!(assembled, z);
    assert_eq!(Scalar::<Real, F64>::new([x]), x);
    let words = [(-0.0_f64).to_bits(), 0x7ff8_0000_0000_0042];
    let encoded = scalar!(Complex, F64, bits words[0], words[1]);
    assert_eq!(encoded.as_bytes(), words.as_bytes());
    assert_eq!(scalar!(Real, I8, bits u8::MAX), scalar!(Real, I8, -1));
    assert_eq!(
        scalar!(Real, Isize, bits usize::MAX),
        scalar!(Real, Isize, -1)
    );
    let h = 0x3c00_u16;
    assert_eq!(
        scalar!(Real, F16, bits h),
        Scalar::multiplicative_identity()
    );
    let f = |raw: Result<f64>| -> Result<_> { Ok(scalar!(Real, F64, raw?)) };
    assert_eq!(f(Ok(3.0))?, x);

    let twice = (&x).result_in(NEW_OBJ).scalar_addition(&x)?.finish();
    assert_eq!(twice, scalar!(Real, F64, 6.0));
    assert_eq!(
        (&z).result_in(NEW_OBJ).magnitude()?.finish(),
        scalar!(Real, F64, 5.0)
    );
    assert_eq!(
        y.result_in(SAME_OBJ).square_root()?.convert(F32)?.finish(),
        scalar!(Real, F32, 2.0)
    );
    let mut n = scalar!(Real, I8, 120);
    let one = scalar!(Real, I8, 1);
    let err = (&mut n)
        .result_in(SAME_OBJ)
        .scalar_addition(&one)?
        .scalar_addition(&scalar!(Real, I8, 7))
        .unwrap_err();
    assert_eq!(err.reason, Reason::Overflow);
    assert_eq!(n, scalar!(Real, I8, 121));
    let failed = n
        .result_in(SAME_OBJ)
        .scalar_division(&scalar!(Real, I8, 0))
        .unwrap_err();
    assert_eq!(failed.input, n);
    assert_eq!(failed.error.reason, Reason::DivisionByZero);

    let labels = IndexSet::new(["x", "y"])?;
    assert_eq!(
        IndexSet::new(["x", "x"]).unwrap_err().reason,
        Reason::Duplicate
    );
    let [first, second] = labels.members() else {
        unreachable!()
    };
    let a: Axis = Axis::new(&labels, Some("component"));
    let info = a.describe();
    assert_eq!(info.extent, 2);
    assert_eq!(info.role, Some("component"));
    assert!(std::ptr::eq(info.indices.unwrap(), labels.members()));
    let empty = Axis::new((&labels, &labels.members()[..0]), None)?;
    assert_eq!(empty.describe().indices, Some(&[][..]));
    assert_eq!(Axis::new(0, None).describe().indices, None);
    let reverse = Axis::new((&labels, [second, first]), None)?;
    assert_eq!(reverse.describe().indices.unwrap()[0], *second);
    assert_eq!(first.describe().set, second.describe().set);
    assert_eq!(
        Axis::new((&labels, [first, first]), None)
            .unwrap_err()
            .reason,
        Reason::Duplicate
    );
    let other = IndexSet::new(["x"])?;
    let foreign = other.index("x")?;
    assert_ne!(first.describe().set, foreign.describe().set);
    assert_eq!(first.describe().key, foreign.describe().key);
    assert_eq!(
        Axis::new((&labels, [&foreign]), None).unwrap_err().reason,
        Reason::Mismatch
    );
    let map = Indexer::new([a.clone()], [a.clone()], Mapping::table([[2], [1]]))?;
    assert_eq!(map.resolve([labels.index("x")?])?, [2]);
    assert!(map.resolve([foreign]).is_err());
    assert!(map.describe().injective);
    assert_eq!(map.describe().source, std::slice::from_ref(&a));
    assert_eq!(map.describe().target, std::slice::from_ref(&a));
    let grid = Grid::uniform(&a, x, y, Nodes::Closed)?;
    assert_eq!(grid.spacing(), Scalar::multiplicative_identity());
    assert!(Grid::uniform(&a, y, x, Nodes::Closed).is_err());
    assert!(grid.coordinates().is_err());
    let cell = Cartesian::<F64, 2>::new(Some([x, y]))?;
    assert_eq!(cell.periods(), Some([x, y]));
    assert!(Cartesian::<F64, 1>::new(Some([scalar!(Real, F64, -1.)])).is_err());
    AttributeKey::<Real, F64, 1>::new("amplitude")?;
    assert!(AttributeKey::<Real, F64, 1>::new("").is_err());
    assert_eq!(
        Vector::new(a.clone(), Fill(x)).unwrap_err().reason,
        Reason::NotInitialized
    );
    assert_eq!(
        RandomStream::new(Seed::fixed(1)).unwrap_err().reason,
        Reason::NotInitialized
    );
    for target in [Execution::Cpu, Execution::Gpu, AUTOMATIC] {
        let outcome = (&x)
            .result_in(NEW_OBJ)
            .execute_on(target)
            .scalar_addition(&y);
        assert_eq!(outcome.unwrap_err().reason, Reason::NotInitialized);
    }
    assert_eq!(
        Runtime::current().unwrap_err().reason,
        Reason::NotInitialized
    );

    let rt = Runtime::DEFAULT.log_from(NORMAL).start()?;
    let before = rt.statistics();
    let _ = Scalar::<Complex, F64>::new([x, scalar!(Real, F64, 4.)]);
    assert_eq!(rt.statistics().since(&before)?.operations().count(), 0);
    assert_eq!(x.result_in(SAME_OBJ).scalar_addition(&x)?.finish(), twice);
    let after = rt.statistics();
    assert_eq!(
        after
            .since(&before)?
            .operations()
            .map(|(_, _, _, r)| r.calls)
            .sum::<u64>(),
        1
    );
    assert_eq!(grid.coordinates()?.read_component(Flat(2))?, y);
    let vector = Vector::new(a, Values([x, y]))?;
    assert_eq!(vector.read_component(ByIndex([&labels.index("x")?]))?, x);
    Ok(())
}
