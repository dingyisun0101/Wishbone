//! Independent byte round trips for the component table and structural layouts.
use wishbone::{
    Result,
    prelude::*,
    runtime::*,
    serialization::region::ImmutableRegion,
    serialization::*,
    storage::{Exceptions, Layout, Storage},
};
#[test]
fn immutable_regions_preserve_bits_and_meaning() -> Result<()> {
    Runtime::setup(RuntimeConfig::default())?;
    macro_rules! check{
        ($($dtype:ty),+)=>{$({
            let value=scalar!(Complex,$dtype,bits 0xaa,0x55)?;
            let snapshot=Dataset::new([("x",&value)],Metadata::new())?.serialize(Purpose::ARCHIVE)?;
            let mut parts=snapshot.parts();
            let bytes=parts.regions["x"].bytes().to_vec();
            assert_eq!(bytes.len(),size_of::<Scalar<Complex,$dtype>>());
            parts.regions.insert("x".into(),ImmutableRegion::new(bytes));
            let bound=Snapshot::from_parts(parts)?;
            assert_eq!(*bound.deserialize(Roots::ALL,Restore::READ)?.get::<Scalar<Complex,$dtype>>("x")?,value);
        })+}
    }
    check!(
        U8, U16, U32, U64, U128, Usize, I8, I16, I32, I64, I128, Isize, F8E4M3FN, F8E5M2, F16,
        BF16, F32, F64, F128
    );
    let neg_zero = scalar!(Real,F64,bits 0x8000000000000000)?;
    let nan = scalar!(Real,F64,bits 0x7ff8000000000042)?;
    let zero = scalar!(Real, F64, 0.0)?;
    let source = Tensor::new([Axis::new(3, None, None)?], Values([nan, zero, neg_zero]))?;
    let selected = source.borrow_slice::<View<'_, _, _, 1>>(
        Selection([AxisSelection::members([3, 1])]),
        Access::READ,
    )?;
    let s = Storage::new(4096, Exceptions(neg_zero, vec![(2, nan), (3000, zero)]))?;
    let uniform = Storage::new(4096, Fill(neg_zero))?;
    let axis = Axis::new(2, None, None)?;
    let matrix = Matrix::new(axis.clone(), axis, Fill(zero), Property::SYMMETRIC)?;
    let snapshot = Dataset::new(
        [("s", &s), ("v", &selected), ("u", &uniform), ("m", &matrix)],
        Metadata::new(),
    )?
    .serialize(Purpose::CHECKPOINT)?;
    let parts = snapshot.parts();
    assert_eq!(parts.regions["s"].bytes().len(), 40);
    assert_eq!(parts.regions["u"].bytes().len(), 8);
    let bytes = parts.regions["v"].bytes();
    assert_eq!(bytes.len(), 16);
    assert_eq!(&bytes[..8], &0x8000000000000000u64.to_le_bytes());
    assert_eq!(&bytes[8..], &0x7ff8000000000042u64.to_le_bytes());
    let restored = Snapshot::from_parts(parts.clone())?.deserialize(Roots::ALL, Restore::READ)?;
    let sparse = restored.get::<Storage<Real, F64>>("s")?;
    let uniform = restored.get::<Storage<Real, F64>>("u")?;
    assert_eq!(sparse.describe().layout, Layout::Sparse);
    let recaptured = Dataset::new([("s", sparse), ("u", uniform)], Metadata::new())?
        .serialize(Purpose::ARCHIVE)?
        .parts();
    for name in ["s", "u"] {
        assert_eq!(
            parts.regions[name].bytes(),
            recaptured.regions[name].bytes()
        );
    }
    assert_eq!(
        restored
            .get::<Matrix<Real, F64>>("m")?
            .describe()
            .properties,
        Property::SYMMETRIC
    );
    Ok(())
}
