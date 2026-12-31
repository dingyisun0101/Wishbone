//! Independent benchmark codec conformance. Neither direction can use
//! the other codec's implementation to construct the expected bytes.
#![cfg(target_endian = "little")]
#[path = "../benches/reference/checkpoint.rs"]
mod reference;

use reference::Checkpoint;
use sha2::{Digest, Sha256};
use std::{collections::BTreeMap, sync::Arc};
use wishbone::{
    Result,
    prelude::*,
    serialization::{
        region::{ImmutableRegion, Parts},
        *,
    },
};
use zerocopy::IntoBytes;

#[test]
fn independent_dense_checkpoint_round_trip() -> Result<()> {
    Runtime::DEFAULT.start()?;
    for n in [13, 8195, 262147] {
        let bits = [0u64, 1 << 63, 0x7ff8000000000007, 1, 2.5_f64.to_bits()];
        let input = Arc::new(
            (0..n)
                .map(|i| f64::from_bits(bits[i % bits.len()]))
                .collect::<Vec<_>>(),
        );
        let checkpoint = Checkpoint::capture(&input);
        assert!(Arc::ptr_eq(&input, &checkpoint.regions["field"]));
        let parts = Parts {
            manifest: checkpoint.manifest.clone(),
            digest: checkpoint.digest,
            regions: BTreeMap::from([(
                "field".into(),
                ImmutableRegion::new(bytemuck::cast_slice(input.as_slice()).to_vec()),
            )]),
        };
        let snapshot = Snapshot::from_parts(parts)?;
        let mut working = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
        let output = working.take::<Tensor<Real, F64, 1>>("field")?;
        for (i, value) in input.iter().enumerate() {
            assert_eq!(
                output.read_component(Flat(i + 1))?.as_bytes(),
                &value.to_le_bytes()
            );
        }
        let native = Dataset::new([("field", &output)], Metadata::new())?
            .serialize(Purpose::CHECKPOINT)?
            .parts();
        let bytes = native.regions["field"].bytes();
        let (words, tail) = bytes.as_chunks::<8>();
        assert!(tail.is_empty());
        let returned = Checkpoint {
            manifest: native.manifest,
            digest: native.digest,
            regions: BTreeMap::from([(
                "field".into(),
                Arc::new(words.iter().copied().map(f64::from_le_bytes).collect()),
            )]),
        };
        let decoded = returned.restore().expect("read Wishbone checkpoint");
        assert_eq!(bytemuck::cast_slice::<f64, u8>(decoded.as_slice()), bytes);
        assert_eq!(bytes, bytemuck::cast_slice::<f64, u8>(input.as_slice()));

        let mut changed = checkpoint.clone();
        changed.digest[0] ^= 1;
        assert!(changed.restore().is_none());
        let mut changed = checkpoint.clone();
        Arc::make_mut(changed.regions.get_mut("field").unwrap())[0] = 1.;
        assert!(changed.restore().is_none());
        let mut changed = checkpoint.clone();
        let mut noncanonical = changed.manifest.to_vec();
        noncanonical.push(b' ');
        changed.digest = Sha256::digest(&noncanonical).into();
        changed.manifest = noncanonical.into();
        assert!(changed.restore().is_none());
        let mut changed = checkpoint;
        let wrong = std::str::from_utf8(&changed.manifest)
            .unwrap()
            .replace("F64", "I64");
        changed.digest = Sha256::digest(wrong.as_bytes()).into();
        changed.manifest = wrong.into_bytes().into();
        assert!(changed.restore().is_none());
    }
    Ok(())
}
