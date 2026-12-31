//! Portable byte order, bit-exact packet encoding and unchanged checkpoint regions.
use wishbone::{Result, prelude::*, serialization::region::ImmutableRegion, serialization::*};
#[test]
fn packets() -> Result<()> {
    Runtime::DEFAULT.start()?;
    let x = scalar!(Complex,F64,bits 0x8000000000000000,0x7ff8000000000042)?;
    let y = scalar!(Complex,F64,bits 0,0x7ff8000000000043)?;
    let mut data = vec![x; 8193];
    for i in (10..data.len()).step_by(173) {
        data[i] = y
    }
    let vector = Vector::new(Axis::new(data.len(), None, None)?, Values(data))?;
    let snapshot =
        |how| Dataset::new([("v", &vector as &dyn Capture)], Metadata::new())?.serialize(how);
    let packed = snapshot((Purpose::ARCHIVE, Compression::AUTOMATIC))?;
    let info = packed.describe();
    assert!(info.roots["v"].compressed);
    let plain = snapshot((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?.parts();
    let checkpoint = snapshot((Purpose::CHECKPOINT, Compression::AUTOMATIC))?.parts();
    assert!(plain.regions["v"].shares_storage(&checkpoint.regions["v"]));
    let bytes = plain.regions["v"].bytes();
    assert_eq!(&bytes[..8], &0x8000000000000000u64.to_le_bytes());
    assert_eq!(&bytes[8..16], &0x7ff8000000000042u64.to_le_bytes());
    assert!(info.roots["v"].encoded_bytes < bytes.len() / 8);
    let restored: Vector<Complex, F64> = Snapshot::from_parts(packed.parts())?
        .deserialize(Roots::ALL, Restore::WORKING)?
        .take("v")?;
    let again = Dataset::new([("v", &restored)], Metadata::new())?
        .serialize((Purpose::ARCHIVE, Compression::UNCOMPRESSED))?;
    assert!(again.parts().regions["v"].bytes() == bytes);
    let mut corrupt = packed.parts();
    let mut data = corrupt.regions["v"].bytes().to_vec();
    data[2] ^= 1;
    corrupt
        .regions
        .insert("v".into(), ImmutableRegion::new(data));
    assert!(Snapshot::from_parts(corrupt).is_err());
    Ok(())
}
