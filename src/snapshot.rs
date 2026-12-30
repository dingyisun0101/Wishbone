//! In-memory v0.1 snapshots. The caller supplies the expected digest independently.
//! Compatible dense numerical buffers are shared until a write requires a private copy.
use crate::memory::Allocation;
use crate::{
    Axis, Category, DType, Domain, Error, Family, IndexSet, Key, Matrix, ObjectId, Property,
    Reason, Result, Role, Runtime, Scalar, Storage, Tensor, TensorSource, Vector, View, ViewMut,
    family::MemberType,
    index::{length, mismatch},
    runtime::run,
    selection::{Lineage, Stage},
    storage::{Buffer, buffer},
};
use serde::{Deserialize, Serialize};
use sha2::{Digest, Sha256};
use std::{
    any::Any,
    collections::{BTreeMap, HashMap, HashSet},
    sync::{Arc, OnceLock},
};
use zerocopy::IntoBytes;

/// User-supplied descriptive metadata. Serialization performs no external lookups.
pub type Metadata = BTreeMap<String, String>;
/// SHA-256 of the exact serialized manifest.
pub type ManifestDigest = [u8; 32];
/// Why the caller is capturing the state.
#[derive(Clone, Copy, Debug, Default, Serialize, Deserialize, PartialEq, Eq)]
pub enum Purpose {
    /// A self-describing object collection.
    #[default]
    ARCHIVE,
    /// A restart point for a continuing calculation.
    CHECKPOINT,
}
/// Access to reconstructed objects.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
pub enum Restore {
    /// Only shared reads.
    READ,
    /// Permit transfer of independently writable owners.
    WORKING,
}
/// Required roots and their dependencies.
pub enum Roots<'a> {
    /// Require the entire collection.
    ALL,
    /// Require these named objects together.
    Named(&'a [&'a str]),
}
trait Payload: Any + Send + Sync {
    fn bytes(&self) -> &[u8];
}
impl Payload for Vec<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
}
impl<D: Domain, T: DType> Payload for Allocation<Scalar<D, T>> {
    fn bytes(&self) -> &[u8] {
        self[..].as_bytes()
    }
}
/// Stable, immutable bytes of one identified region.
#[derive(Clone)]
pub struct ImmutableRegion(Arc<dyn Payload>);
impl std::fmt::Debug for ImmutableRegion {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("ImmutableRegion")
            .field("length", &self.bytes().len())
            .finish()
    }
}
impl ImmutableRegion {
    /// Take ownership of externally supplied bytes. Integrity is checked against the manifest.
    pub fn new(bytes: Vec<u8>) -> Self {
        Self(Arc::new(bytes))
    }
    /// Exact region contents in the declared byte order.
    pub fn bytes(&self) -> &[u8] {
        self.0.bytes()
    }
    /// Check whether two snapshots keep the same allocation alive.
    pub fn shares_storage(&self, other: &Self) -> bool {
        Arc::ptr_eq(&self.0, &other.0)
    }
}
/// Separately transferable manifest and named payload regions.
#[derive(Debug, Clone)]
pub struct Parts {
    /// Immutable manifest bytes.
    pub manifest: Arc<[u8]>,
    /// Expected checksum. Protect it independently of stored parts.
    pub digest: ManifestDigest,
    /// Region names and stable bytes. Removing or replacing entries does not change the snapshot.
    pub regions: BTreeMap<String, ImmutableRegion>,
}

#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
enum Form {
    Scalar,
    Storage,
    Tensor,
    Vector,
    Matrix,
    Scalars,
    Vectors,
    Matrices,
    Index,
    Set,
    Axis,
    Indexer { sources: usize, direct: bool },
}
#[derive(Debug, Serialize, Deserialize, Clone, Copy, PartialEq, Eq)]
enum Layout {
    Dense,
    Uniform,
    Sparse,
}
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct AxisSpec {
    extent: usize,
    set: Option<u64>,
    keys: Vec<Key>,
    role: Option<String>,
}
impl AxisSpec {
    fn record(a: &Axis) -> Self {
        let (extent, members, role) = a.describe();
        let keys = members
            .unwrap_or_default()
            .iter()
            .map(|i| i.describe().1.clone())
            .collect();
        Self {
            extent,
            set: a.set_id().map(|x| x.0),
            keys,
            role: role.map(str::to_owned),
        }
    }
    fn recover(&self, ids: &mut HashMap<u64, ObjectId>) -> Result<Axis> {
        let labels = if let Some(set) = self.set {
            let id = *ids.entry(set).or_insert_with(ObjectId::fresh);
            let set = IndexSet::with_id(id, self.keys.clone())?;
            Some((id, set.members().to_vec()))
        } else {
            if !self.keys.is_empty() {
                return Err(format_error("positional keys"));
            }
            None
        };
        Axis::build(self.extent, labels, self.role.as_deref().map(Into::into))
    }
}
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct SourceAxes {
    axes: Vec<AxisSpec>,
    stages: Vec<Stage>,
}
impl SourceAxes {
    fn record(mut source: Option<&Lineage>) -> Vec<Self> {
        let mut result = Vec::new();
        while let Some(s) = source {
            result.push(Self {
                axes: s.axes.iter().map(AxisSpec::record).collect(),
                stages: s.stages(),
            });
            source = s.earlier.as_deref();
        }
        result
    }
    fn recover(
        chain: &[Self],
        mut visible: usize,
        ids: &mut HashMap<u64, ObjectId>,
    ) -> Result<Option<Arc<Lineage>>> {
        let mut levels = Vec::new();
        for s in chain {
            let axes = s
                .axes
                .iter()
                .map(|a| a.recover(ids))
                .collect::<Result<Vec<_>>>()?;
            let n = length(&axes)?;
            levels.push((axes, &s.stages, visible));
            visible = n;
        }
        let mut result = None;
        for (axes, stages, n) in levels.into_iter().rev() {
            result = Some(Lineage::recover(axes, stages, n, result)?);
        }
        Ok(result)
    }
}
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Spec {
    history: Vec<SourceAxes>,
    form: Form,
    properties: u8,
    axes: Vec<AxisSpec>,
    dtype: String,
    width: u32,
    components: usize,
    entries: usize,
    layout: Layout,
    bytes: usize,
    digest: ManifestDigest,
}
#[derive(Debug, Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Manifest {
    version: String,
    identity: u64,
    purpose: Purpose,
    byte_order: String,
    metadata: Metadata,
    roots: BTreeMap<String, Spec>,
}
fn checksum(bytes: &[u8]) -> ManifestDigest {
    Sha256::digest(bytes).into()
}
fn format_error(detail: impl Into<String>) -> Error {
    Error::new("snapshot", Category::Format, Reason::Mismatch, detail)
}
fn integrity(name: &str) -> Error {
    Error::new("verify", Category::Integrity, Reason::Digest, name)
}
fn type_error(detail: impl Into<String>) -> Error {
    Error::new("restore", Category::Type, Reason::Mismatch, detail)
}
fn missing(name: &str) -> Error {
    Error::new("snapshot", Category::Index, Reason::Missing, name)
}

/// Prepared logical metadata with one protected numerical region.
pub struct Captured {
    spec: Spec,
    region: ImmutableRegion,
}
/// Named scientific objects that can participate in a consistent snapshot.
pub trait Capture {
    #[doc(hidden)]
    fn capture(&self) -> Result<Captured>;
}
fn capture_storage<D: Domain, T: DType>(
    storage: &Storage<D, T>,
    axes: &[Axis],
    form: Form,
    properties: u8,
    source: Option<&Lineage>,
) -> Result<Captured> {
    let (layout, region) = match &storage.buffer {
        Buffer::Dense(data) if cfg!(target_endian = "little") => {
            (Layout::Dense, ImmutableRegion(data.clone()))
        }
        Buffer::Uniform(x) => (
            Layout::Uniform,
            ImmutableRegion(Arc::new(Allocation::from_vec(vec![*x])?)),
        ),
        Buffer::Sparse(bg, entries) => {
            let width = size_of::<Scalar<D, T>>();
            let n = entries
                .len()
                .checked_mul(width + 8)
                .and_then(|n| n.checked_add(width))
                .ok_or_else(|| Error::capacity("serialize"))?;
            let mut bytes = buffer(n)?;
            bytes.extend_from_slice(bg.as_bytes());
            for &(i, x) in entries.iter() {
                bytes.extend_from_slice(&(i as u64).to_le_bytes());
                bytes.extend_from_slice(x.as_bytes());
            }
            (Layout::Sparse, ImmutableRegion::new(bytes))
        }
        Buffer::Dense(_) => return Err(format_error("unsupported byte order")),
    };
    Ok(Captured {
        spec: Spec {
            history: SourceAxes::record(source),
            form,
            properties,
            axes: axes.iter().map(AxisSpec::record).collect(),
            dtype: T::NAME.into(),
            width: T::FORMAT.bits(),
            components: D::COUNT,
            entries: storage.len,
            layout,
            bytes: region.bytes().len(),
            digest: [0; 32],
        },
        region,
    })
}
// Identity roots have no numerical domain. Their axes share the same recorded
// namespace as every numerical and graph root in the snapshot.
fn capture_metadata(form: Form, axes: &[Axis], payload: Vec<u8>) -> Captured {
    Captured {
        spec: Spec {
            form,
            history: vec![],
            properties: 0,
            axes: axes.iter().map(AxisSpec::record).collect(),
            dtype: String::new(),
            width: 0,
            components: 0,
            entries: 0,
            layout: Layout::Dense,
            bytes: payload.len(),
            digest: [0; 32],
        },
        region: ImmutableRegion::new(payload),
    }
}
impl Capture for Axis {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(
            Form::Axis,
            std::slice::from_ref(self),
            vec![],
        ))
    }
}
impl Capture for IndexSet {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(Form::Set, &[self.axis()?], vec![]))
    }
}
impl Capture for crate::Index {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(
            Form::Index,
            &[IndexSet::existing(vec![self.clone()])?.axis()?],
            vec![],
        ))
    }
}
impl<const N: usize, const S: usize> Capture for crate::Indexer<N, S> {
    fn capture(&self) -> Result<Captured> {
        let (source, target, _) = self.describe();
        let mut axes = source.to_vec();
        axes.extend_from_slice(target);
        let pairs = self.record();
        let direct = pairs.is_none();
        let mut payload = Vec::new();
        for (a, b) in pairs.unwrap_or_default() {
            payload.extend_from_slice(&(a as u64).to_le_bytes());
            payload.extend_from_slice(&(b as u64).to_le_bytes());
        }
        let mut root = capture_metadata(Form::Indexer { sources: S, direct }, &axes, payload);
        root.spec.entries = length(target)?;
        root.spec.history = SourceAxes::record(self.history());
        Ok(root)
    }
}
fn read_pairs(bytes: &[u8]) -> Result<Vec<(usize, usize)>> {
    if !bytes.len().is_multiple_of(16) {
        return Err(format_error("mapping length"));
    }
    let offsets = |chunk: &[u8]| {
        usize::try_from(u64::from_le_bytes(chunk.try_into().unwrap()))
            .map_err(|_| format_error("mapping offset"))
    };
    bytes
        .as_chunks::<16>()
        .0
        .iter()
        .map(|p| Ok((offsets(&p[..8])?, offsets(&p[8..])?)))
        .collect()
}
impl<D: Domain, T: DType> Capture for Scalar<D, T> {
    fn capture(&self) -> Result<Captured> {
        capture_storage(
            &Storage::dense(crate::runtime::Owner::fresh(), vec![*self])?,
            &[],
            Form::Scalar,
            0,
            None,
        )
    }
}
impl<D: Domain, T: DType> Capture for Storage<D, T> {
    fn capture(&self) -> Result<Captured> {
        capture_storage(self, &[], Form::Storage, 0, None)
    }
}
impl<D: Domain, T: DType, const N: usize> Capture for Tensor<D, T, N> {
    fn capture(&self) -> Result<Captured> {
        capture_storage(
            &self.storage,
            &self.axes,
            Form::Tensor,
            0,
            self.lineage.as_deref(),
        )
    }
}
impl<D: Domain, T: DType> Capture for Vector<D, T> {
    fn capture(&self) -> Result<Captured> {
        capture_storage(
            &self.data.storage,
            &self.data.axes,
            Form::Vector,
            0,
            self.data.lineage.as_deref(),
        )
    }
}
impl<D: Domain, T: DType> Capture for Matrix<D, T> {
    fn capture(&self) -> Result<Captured> {
        capture_storage(
            &self.data.storage,
            &self.data.axes,
            Form::Matrix,
            self.describe().properties.0,
            self.data.lineage.as_deref(),
        )
    }
}
fn family_form<M: MemberType>() -> Result<Form> {
    match M::ROLES {
        [] => Ok(Form::Scalars),
        [Role::COMPONENT] => Ok(Form::Vectors),
        [Role::ROW, Role::COLUMN] => Ok(Form::Matrices),
        _ => Err(format_error("unsupported member roles")),
    }
}
impl<M: MemberType, const N: usize> Capture for Family<M, N> {
    fn capture(&self) -> Result<Captured> {
        capture_storage(
            &self.data.storage,
            &self.data.axes,
            family_form::<M>()?,
            0,
            self.data.lineage.as_deref(),
        )
    }
}
impl<D: Domain, T: DType, const N: usize> Capture for View<'_, D, T, N> {
    fn capture(&self) -> Result<Captured> {
        let n = length(&self.plan.axes)?;
        let mut data = buffer(n)?;
        data.extend((0..n).map(|i| self.get(i)));
        capture_storage(
            &Storage::dense(crate::runtime::Owner::fresh(), data)?,
            &self.plan.axes,
            Form::Tensor,
            0,
            self.plan.lineage().as_deref(),
        )
    }
}
impl<D: Domain, T: DType, const N: usize> Capture for ViewMut<'_, D, T, N> {
    fn capture(&self) -> Result<Captured> {
        self.as_view().capture()
    }
}

/// A consistent set of shared borrows, consumed by serialization.
pub struct Dataset<'a> {
    roots: BTreeMap<String, &'a dyn Capture>,
    metadata: Metadata,
}
/// A purpose and an optional previous immutable snapshot to share unchanged revisions.
pub struct Encoding<'a> {
    purpose: Purpose,
    previous: Option<&'a Snapshot>,
}
impl From<Purpose> for Encoding<'_> {
    fn from(purpose: Purpose) -> Self {
        Self {
            purpose,
            previous: None,
        }
    }
}
impl<'a> From<(Purpose, &'a Snapshot)> for Encoding<'a> {
    fn from((purpose, previous): (Purpose, &'a Snapshot)) -> Self {
        Self {
            purpose,
            previous: Some(previous),
        }
    }
}
impl<'a> Dataset<'a> {
    /// Bind unique nonempty root names. The references keep the captured objects stable.
    pub fn new<const N: usize>(
        objects: [(&str, &'a dyn Capture); N],
        metadata: Metadata,
    ) -> Result<Self> {
        Runtime::current()?;
        if N == 0 {
            return Err(format_error("dataset requires a root"));
        }
        let mut roots = BTreeMap::new();
        for (name, source) in objects {
            if name.is_empty() || roots.insert(name.to_owned(), source).is_some() {
                return Err(format_error("duplicate or empty root name"));
            }
        }
        Ok(Self { roots, metadata })
    }
    /// Capture immutable regions and bind them to their metadata with SHA-256.
    pub fn serialize<'s>(self, options: impl Into<Encoding<'s>>) -> Result<Snapshot> {
        let options = options.into();
        run("serialize", None, "snapshot", self.roots.len(), || {
            if cfg!(target_endian = "big") {
                return Err(format_error("unsupported byte order"));
            }
            let mut roots = BTreeMap::new();
            let mut regions = BTreeMap::new();
            for (name, source) in self.roots {
                let Captured { mut spec, region } = source.capture()?;
                let previous = options.previous.filter(|s| {
                    s.parts
                        .regions
                        .get(&name)
                        .is_some_and(|old| region.shares_storage(old))
                });
                spec.digest = if let Some(prior) = previous {
                    prior.schema.roots[&name].digest
                } else {
                    checksum(region.bytes())
                };
                regions.insert(name.clone(), region);
                roots.insert(name, spec);
            }
            let schema = Manifest {
                version: "v0.1".into(),
                identity: ObjectId::fresh().0,
                purpose: options.purpose,
                byte_order: "little".into(),
                metadata: self.metadata,
                roots,
            };
            let manifest: Arc<[u8]> = serde_json::to_vec(&schema)
                .map_err(|e| format_error(e.to_string()))?
                .into();
            let digest = checksum(&manifest);
            Ok(Snapshot {
                parts: Parts {
                    manifest,
                    digest,
                    regions,
                },
                schema,
            })
        })
    }
}

/// A verified snapshot with no I/O or background activity.
#[derive(Debug)]
pub struct Snapshot {
    parts: Parts,
    schema: Manifest,
}
/// Amount of data covered by an integrity check.
#[derive(Debug)]
pub struct Verification {
    /// Number of named roots verified.
    pub objects: usize,
    /// Number of region bytes checked.
    pub bytes: usize,
}
impl Spec {
    /// Validate lengths, encodings and sparse coverage before binding any typed object.
    fn validate(&self, bytes: &[u8]) -> Result<()> {
        SourceAxes::recover(&self.history, self.entries, &mut HashMap::new())?;
        if matches!(
            self.form,
            Form::Index | Form::Set | Form::Axis | Form::Indexer { .. }
        ) {
            if self.width != 0
                || self.components != 0
                || self.properties != 0
                || !self.dtype.is_empty()
                || self.layout != Layout::Dense
            {
                return Err(format_error("numerical declaration on index root"));
            }
            let mut ids = HashMap::new();
            let axes = self
                .axes
                .iter()
                .map(|a| a.recover(&mut ids))
                .collect::<Result<Vec<_>>>()?;
            if let Form::Indexer { sources, direct } = self.form {
                if sources == 0 || sources >= axes.len() {
                    return Err(format_error("invalid mapping orders"));
                }
                let (src, dst) = axes.split_at(sources);
                let n = length(src)?;
                let m = length(dst)?;
                if self.entries != m || src.iter().any(|a| a.set_id().is_none()) {
                    return Err(format_error("mapping domain"));
                }
                if direct {
                    if !bytes.is_empty() || src != dst || !self.history.is_empty() {
                        return Err(format_error("invalid direct mapping"));
                    }
                } else {
                    let pairs = read_pairs(bytes)?;
                    let mut source = HashSet::new();
                    let mut target = HashSet::new();
                    for &(a, b) in &pairs {
                        if a >= n || b >= m {
                            return Err(format_error("mapping outside axes"));
                        }
                        source.insert(a);
                        target.insert(b);
                    }
                    if pairs.windows(2).any(|p| p[0] >= p[1])
                        || (source.len() != pairs.len() && target.len() != pairs.len())
                    {
                        return Err(format_error("invalid mapping relation"));
                    }
                }
            } else if axes.len() != 1
                || self.entries != 0
                || !bytes.is_empty()
                || !self.history.is_empty()
                || self.form != Form::Axis && axes[0].set_id().is_none()
                || self.form == Form::Index && axes[0].len != 1
            {
                return Err(format_error("invalid index root"));
            }
            return Ok(());
        }
        let bits = match self.dtype.as_str() {
            "U8" | "I8" | "F8E4M3FN" | "F8E5M2" => 8,
            "U16" | "I16" | "F16" | "BF16" => 16,
            "U32" | "I32" | "F32" => 32,
            "U64" | "I64" | "F64" => 64,
            "U128" | "I128" | "F128" => 128,
            "Usize" | "Isize" => usize::BITS,
            _ => return Err(format_error("unknown dtype")),
        };
        if bits != self.width || !(1..=2).contains(&self.components) {
            return Err(format_error("invalid component type"));
        }
        let width = self.components * bits as usize / 8;
        let order = self.axes.len();
        let valid = match self.form {
            Form::Scalar => order == 0 && self.entries == 1,
            Form::Storage => order == 0,
            Form::Tensor | Form::Scalars => order > 0,
            Form::Vector => order == 1,
            Form::Matrix => order == 2,
            Form::Vectors => order >= 2,
            Form::Matrices => order >= 3,
            _ => false,
        };
        if !valid || self.properties > 31 || self.form != Form::Matrix && self.properties != 0 {
            return Err(format_error("invalid object form or properties"));
        }
        let mut count = if self.axes.iter().any(|a| a.extent == 0) {
            0usize
        } else {
            1usize
        };
        for a in &self.axes {
            count = count
                .checked_mul(a.extent)
                .ok_or_else(|| format_error("shape overflow"))?;
            if a.set.is_some() && a.extent != a.keys.len()
                || a.set.is_none() && !a.keys.is_empty()
                || a.keys.iter().collect::<HashSet<_>>().len() != a.keys.len()
            {
                return Err(format_error("invalid index metadata"));
            }
        }
        if order != 0 && self.entries != count {
            return Err(format_error("inconsistent extents"));
        }
        match self.layout {
            Layout::Dense if self.entries.checked_mul(width) != Some(bytes.len()) => {
                return Err(format_error("dense length"));
            }
            Layout::Uniform if bytes.len() != width => return Err(format_error("uniform length")),
            Layout::Sparse => {
                if bytes.len() < width || !(bytes.len() - width).is_multiple_of(width + 8) {
                    return Err(format_error("sparse length"));
                }
                let mut last = None;
                for row in bytes[width..].chunks_exact(width + 8) {
                    let p = u64::from_le_bytes(row[..8].try_into().unwrap());
                    if p >= self.entries as u64 || last.is_some_and(|prev| p <= prev) {
                        return Err(format_error("invalid sparse positions"));
                    }
                    last = Some(p);
                }
            }
            _ => {}
        }
        Ok(())
    }
}

impl Snapshot {
    /// Retain immutable bytes without copying numerical payloads.
    pub fn parts(&self) -> Parts {
        self.parts.clone()
    }
    /// Validate a supplied manifest and all its named regions before accepting them.
    pub fn from_parts(parts: Parts) -> Result<Self> {
        run("from_parts", None, "snapshot", parts.regions.len(), || {
            if checksum(&parts.manifest) != parts.digest {
                return Err(integrity("manifest"));
            }
            let schema: Manifest =
                serde_json::from_slice(&parts.manifest).map_err(|e| format_error(e.to_string()))?;
            if schema.version != "v0.1"
                || schema.byte_order != "little"
                || schema.roots.is_empty()
                || schema.roots.keys().any(String::is_empty)
            {
                return Err(format_error("incompatible manifest"));
            }
            if serde_json::to_vec(&schema)
                .map_err(|e| format_error(e.to_string()))?
                .as_slice()
                != parts.manifest.as_ref()
            {
                return Err(format_error("noncanonical or ambiguous manifest"));
            }
            if parts
                .regions
                .keys()
                .any(|name| !schema.roots.contains_key(name))
            {
                return Err(format_error("unreferenced region"));
            }
            let snapshot = Self { parts, schema };
            snapshot.check(&Roots::ALL)?;
            Ok(snapshot)
        })
    }
    /// Purpose, caller metadata and the names of all roots.
    pub fn describe(&self) -> (Purpose, &Metadata, impl Iterator<Item = &str>) {
        (
            self.schema.purpose,
            &self.schema.metadata,
            self.schema.roots.keys().map(String::as_str),
        )
    }
    fn names<'a>(&'a self, roots: &Roots<'_>) -> Result<Vec<&'a str>> {
        match roots {
            Roots::ALL => Ok(self.schema.roots.keys().map(String::as_str).collect()),
            Roots::Named(names) => {
                let mut seen = HashSet::new();
                names
                    .iter()
                    .map(|&name| {
                        if !seen.insert(name) {
                            return Err(format_error("duplicate root request"));
                        }
                        self.schema
                            .roots
                            .get_key_value(name)
                            .map(|(k, _)| k.as_str())
                            .ok_or_else(|| missing(name))
                    })
                    .collect()
            }
        }
    }
    fn check(&self, roots: &Roots<'_>) -> Result<Verification> {
        let names = self.names(roots)?;
        let mut bytes = 0usize;
        for &name in &names {
            let spec = &self.schema.roots[name];
            let region = self
                .parts
                .regions
                .get(name)
                .ok_or_else(|| integrity(name))?;
            let data = region.bytes();
            if spec.bytes != data.len() || spec.digest != checksum(data) {
                return Err(integrity(name));
            }
            spec.validate(data)?;
            bytes = bytes
                .checked_add(data.len())
                .ok_or_else(|| Error::capacity("verify"))?;
        }
        Ok(Verification {
            objects: names.len(),
            bytes,
        })
    }
    /// Explicitly recheck the requested immutable regions.
    pub fn verify(&self, roots: Roots<'_>) -> Result<Verification> {
        run("verify", None, "snapshot", self.schema.roots.len(), || {
            self.check(&roots)
        })
    }
    /// Restore one shared set identity per recorded set, including differently ordered axes.
    pub fn deserialize(&self, roots: Roots<'_>, access: Restore) -> Result<Restored> {
        run(
            "deserialize",
            None,
            "snapshot",
            self.schema.roots.len(),
            || {
                // Snapshot construction already validated every immutable region.
                let mut ids = HashMap::new();
                let mut objects = BTreeMap::new();
                for name in self.names(&roots)? {
                    let spec = self.schema.roots[name].clone();
                    let axes = spec
                        .axes
                        .iter()
                        .map(|a| a.recover(&mut ids))
                        .collect::<Result<_>>()?;
                    let lineage = SourceAxes::recover(&spec.history, spec.entries, &mut ids)?;
                    let region = self.parts.regions[name].clone();
                    objects.insert(
                        name.to_owned(),
                        Entry {
                            spec,
                            axes,
                            lineage,
                            region,
                            value: OnceLock::new(),
                        },
                    );
                }
                Ok(Restored {
                    objects,
                    access,
                    metadata: self.schema.metadata.clone(),
                })
            },
        )
    }
}

/// One protected root. The first typed request binds its in-process representation.
pub struct Entry {
    spec: Spec,
    axes: Vec<Axis>,
    lineage: Option<Arc<Lineage>>,
    region: ImmutableRegion,
    value: OnceLock<Box<dyn Any + Send + Sync>>,
}
impl Entry {
    fn decode<D: Domain, T: DType>(&self, form: Form) -> Result<Storage<D, T>> {
        let spec = &self.spec;
        if spec.form != form
            || spec.dtype != T::NAME
            || spec.width != T::FORMAT.bits()
            || spec.components != D::COUNT
        {
            return Err(type_error(format!(
                "expected {form:?} with {} {} components, got {:?} with {} {}",
                D::COUNT,
                T::NAME,
                spec.form,
                spec.components,
                spec.dtype
            )));
        }
        let bytes = self.region.bytes();
        let width = size_of::<Scalar<D, T>>();
        let scalar = |chunk: &[u8]| {
            let w = T::FORMAT.bits() as usize / 8;
            let bits = D::array(|i| {
                let mut word = [0u8; 16];
                word[..w].copy_from_slice(&chunk[i * w..(i + 1) * w]);
                u128::from_le_bytes(word)
            });
            Scalar::<D, T>::__bits(bits)
        };
        let data = match spec.layout {
            Layout::Uniform => Buffer::Uniform(scalar(bytes)?),
            Layout::Dense => {
                let region: Arc<dyn Any + Send + Sync> = self.region.0.clone();
                if let Ok(existing) = region.downcast::<Allocation<Scalar<D, T>>>() {
                    Buffer::Dense(existing)
                } else {
                    let mut values = buffer(spec.entries)?;
                    for word in bytes.chunks_exact(width) {
                        values.push(scalar(word)?)
                    }
                    Buffer::Dense(Arc::new(Allocation::from_vec(values)?))
                }
            }
            Layout::Sparse => {
                let mut entries = buffer((bytes.len() - width) / (width + 8))?;
                for item in bytes[width..].chunks_exact(width + 8) {
                    let index = u64::from_le_bytes(item[..8].try_into().unwrap()) as usize;
                    entries.push((index, scalar(&item[8..])?));
                }
                Buffer::Sparse(
                    scalar(&bytes[..width])?,
                    Box::new(Allocation::from_vec(entries)?),
                )
            }
        };
        Ok(Storage {
            id: crate::runtime::Owner::fresh(),
            len: spec.entries,
            buffer: data,
        })
    }
    fn tensor<D: Domain, T: DType, const N: usize>(&self, form: Form) -> Result<Tensor<D, T, N>> {
        let axes = self
            .axes
            .clone()
            .try_into()
            .map_err(|_| mismatch("recorded order differs"))?;
        Ok(Tensor {
            lineage: self.lineage.clone(),
            axes,
            storage: self.decode(form)?,
        })
    }
}
/// An object that checks its declared type against a protected snapshot entry.
pub trait Decode: Any + Send + Sync + Sized {
    #[doc(hidden)]
    fn decode(entry: &Entry) -> Result<Self>;
}
impl Decode for Axis {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::Axis {
            return Err(type_error("expected axis"));
        }
        Ok(entry.axes[0].clone())
    }
}
impl Decode for IndexSet {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::Set {
            return Err(type_error("expected index set"));
        }
        let axis = &entry.axes[0];
        Self::with_id(
            axis.set_id().unwrap(),
            axis.describe()
                .1
                .unwrap()
                .iter()
                .map(|i| i.describe().1.clone()),
        )
    }
}
impl Decode for crate::Index {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::Index {
            return Err(type_error("expected index"));
        }
        Ok(entry.axes[0].describe().1.unwrap()[0].clone())
    }
}
impl<const N: usize, const S: usize> Decode for crate::Indexer<N, S> {
    fn decode(entry: &Entry) -> Result<Self> {
        let Form::Indexer { sources, direct } = entry.spec.form else {
            return Err(type_error("expected indexer"));
        };
        if sources != S || entry.axes.len() - sources != N {
            return Err(mismatch("indexer order"));
        }
        let source = std::array::from_fn(|i| entry.axes[i].clone());
        let target = std::array::from_fn(|i| entry.axes[S + i].clone());
        let pairs = if direct {
            None
        } else {
            Some(read_pairs(entry.region.bytes())?)
        };
        Self::recover(source, target, entry.lineage.clone(), pairs.as_deref())
    }
}
impl<D: Domain, T: DType> Decode for Scalar<D, T> {
    fn decode(entry: &Entry) -> Result<Self> {
        Ok(entry.decode(Form::Scalar)?.get(0))
    }
}
impl<D: Domain, T: DType> Decode for Storage<D, T> {
    fn decode(entry: &Entry) -> Result<Self> {
        entry.decode(Form::Storage)
    }
}
impl<D: Domain, T: DType, const N: usize> Decode for Tensor<D, T, N> {
    fn decode(entry: &Entry) -> Result<Self> {
        entry.tensor(Form::Tensor)
    }
}
impl<D: Domain, T: DType> Decode for Vector<D, T> {
    fn decode(entry: &Entry) -> Result<Self> {
        Ok(Vector::wrap(entry.tensor(Form::Vector)?))
    }
}
impl<D: Domain, T: DType> Decode for Matrix<D, T> {
    fn decode(entry: &Entry) -> Result<Self> {
        Ok(Matrix::from_tensor(
            entry.tensor(Form::Matrix)?,
            [Role::ROW, Role::COLUMN],
            Property(entry.spec.properties),
        )?)
    }
}
impl<M: MemberType + Send + Sync + 'static, const N: usize> Decode for Family<M, N> {
    fn decode(entry: &Entry) -> Result<Self> {
        if N <= M::ROLES.len() {
            return Err(mismatch("missing membership axis"));
        }
        Ok(Family::wrap(entry.tensor(family_form::<M>()?)?))
    }
}

/// A validated root collection. All reconstructed objects share a single index namespace.
pub struct Restored {
    objects: BTreeMap<String, Entry>,
    access: Restore,
    /// Preserved caller metadata.
    pub metadata: Metadata,
}
impl Restored {
    /// Request an exact type. A mismatch never consumes a root or casts its values.
    pub fn get<T: Decode>(&self, name: &str) -> Result<&T> {
        let entry = self.objects.get(name).ok_or_else(|| missing(name))?;
        if entry.value.get().is_none() {
            let value = T::decode(entry)?;
            entry.value.get_or_init(|| Box::new(value));
        }
        entry
            .value
            .get()
            .and_then(|x| x.downcast_ref())
            .ok_or_else(|| type_error(name))
    }
    /// Move a working root out of the group, retaining the entry on failure.
    pub fn take<T: Decode>(&mut self, name: &str) -> Result<T> {
        if self.access != Restore::WORKING {
            return Err(Error::new(
                "take",
                Category::Access,
                Reason::Mismatch,
                "read-only dataset",
            ));
        }
        self.get::<T>(name)?;
        let entry = self
            .objects
            .remove(name)
            .expect("root checked before transfer");
        Ok(*entry
            .value
            .into_inner()
            .expect("typed root")
            .downcast::<T>()
            .expect("type already checked"))
    }
}
