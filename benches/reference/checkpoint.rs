//! Independent v0.1 reader and writer for the checkpoint benchmark only.
//! A single unnamed positional axis, dense real F64 and one root named
//! "field". Reject every other schema. No Wishbone code runs in this module.
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    collections::BTreeMap,
    sync::{
        Arc,
        atomic::{AtomicU64, Ordering},
    },
};

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: String,
    identity: u64,
    purpose: String,
    byte_order: String,
    metadata: BTreeMap<String, String>,
    roots: BTreeMap<String, Field>,
    aliases: BTreeMap<String, String>,
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Field {
    attributes: [(); 0],
    history: [(); 0],
    form: String,
    properties: u8,
    declarations: [(); 0],
    axes: [Axis; 1],
    dtype: String,
    width: u32,
    components: usize,
    entries: usize,
    layout: String,
    runs: bool,
    bytes: usize,
    digest: [u8; 32],
}

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Axis {
    extent: usize,
    set: Option<u64>,
    keys: [(); 0],
    role: Option<String>,
}

fn digest(bytes: &[u8]) -> [u8; 32] {
    Sha256::digest(bytes).into()
}

#[derive(Clone)]
pub struct Checkpoint {
    pub manifest: Arc<[u8]>,
    pub digest: [u8; 32],
    pub regions: BTreeMap<String, Arc<Vec<f64>>>,
}

impl Checkpoint {
    pub fn capture(values: &Arc<Vec<f64>>) -> Self {
        static SERIAL: AtomicU64 = AtomicU64::new(1);
        let bytes = bytemuck::cast_slice(values.as_slice());
        let field = Field {
            attributes: [],
            history: [],
            form: "Tensor".into(),
            properties: 0,
            declarations: [],
            axes: [Axis {
                extent: values.len(),
                set: None,
                keys: [],
                role: None,
            }],
            dtype: "F64".into(),
            width: 64,
            components: 1,
            entries: values.len(),
            layout: "Dense".into(),
            runs: false,
            bytes: bytes.len(),
            digest: digest(bytes),
        };
        let record = Manifest {
            version: "v0.1".into(),
            identity: SERIAL.fetch_add(1, Ordering::Relaxed),
            purpose: "CHECKPOINT".into(),
            byte_order: "little".into(),
            metadata: BTreeMap::new(),
            roots: BTreeMap::from([("field".into(), field)]),
            aliases: BTreeMap::new(),
        };
        let manifest = serde_json::to_vec(&record).unwrap();
        Self {
            digest: digest(&manifest),
            manifest: manifest.into(),
            regions: BTreeMap::from([("field".into(), Arc::clone(values))]),
        }
    }

    pub fn restore(self) -> Option<Arc<Vec<f64>>> {
        if !cfg!(target_endian = "little") || self.digest != digest(&self.manifest) {
            return None;
        }
        let record: Manifest = serde_json::from_slice(&self.manifest).ok()?;
        if record.version != "v0.1"
            || record.purpose != "CHECKPOINT"
            || record.byte_order != "little"
            || !record.metadata.is_empty()
            || !record.aliases.is_empty()
            || record.roots.len() != 1
            || self.regions.len() != 1
            || serde_json::to_vec(&record).ok()?.as_slice() != self.manifest.as_ref()
        {
            return None;
        }
        let values = self.regions.get("field")?;
        let field = record.roots.get("field")?;
        let axis = &field.axes[0];
        let bytes = bytemuck::cast_slice(values.as_slice());
        if field.form != "Tensor"
            || field.properties != 0
            || field.dtype != "F64"
            || field.width != 64
            || field.components != 1
            || field.layout != "Dense"
            || field.runs
            || axis.set.is_some()
            || axis.role.is_some()
            || axis.extent != values.len()
            || field.entries != values.len()
            || field.bytes != bytes.len()
            || field.digest != digest(bytes)
        {
            return None;
        }
        Some(Arc::clone(values))
    }
}
