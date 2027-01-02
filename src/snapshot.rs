//! In-memory v0.1 snapshots. The caller supplies the expected digest independently.
//! Compatible dense numerical buffers are shared until a write requires a private copy.
mod codec;
use crate::memory::{Allocation, Draft};
use crate::{
    Axis, Category, DType, Domain, Error, Family, IndexSet, Key, Matrix, ObjectId, Property,
    Reason, Result, Role, Runtime, Scalar, Storage, Tensor, TensorSource, Vector, View, ViewMut,
    family::MemberType,
    index::{length, mismatch},
    runtime::run,
    selection::{Lineage, Stage},
    storage::{Buffer, buffer},
};
pub use codec::Compression;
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
impl Payload for Allocation<u8> {
    fn bytes(&self) -> &[u8] {
        self
    }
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
/// Retained mathematical form, including graph guarantees independent of current edges.
pub enum Form {
    /// One numerical value.
    Scalar,
    /// Linear storage with no declared axes.
    Storage,
    /// Fixed-order tensor.
    Tensor,
    /// One component axis.
    Vector,
    /// Row and column axes.
    Matrix,
    /// Family of scalars.
    Scalars,
    /// Family of vectors.
    Vectors,
    /// Family of matrices.
    Matrices,
    /// Graph, including its declared directionality and arity.
    Graph {
        /// Directed edges are permitted.
        directed: bool,
        /// Undirected edges are permitted.
        undirected: bool,
        /// Every edge must have exactly two incidences.
        binary: bool,
        /// None for a graph, otherwise the comparison of its owning endpoint map.
        #[serde(deserialize_with = "Deserialize::deserialize")]
        comparison: Option<crate::graph::EndpointOrder>,
    },
    /// Frozen relation with one visible membership axis.
    UnorderedPairs,
    /// Indexed random stream, cursor and logical axis bindings.
    RandomStream,
    /// Stateful sequential stream with all logical lanes.
    NativeStream,
    /// Identity-valued family. A nonzero width records the unsigned histogram dtype.
    Assignments {
        /// Count width in bits or zero for an ordinary family.
        width: u32,
        /// Distinguish pointer-sized counts from fixed-width types.
        native: bool,
    },
    /// Exact integer measure with an explicit cumulative capacity.
    IntegerWeights {
        /// Width of each weight.
        width: u32,
        /// Signed dtype with nonnegative values.
        signed: bool,
        /// Pointer-sized dtype.
        native: bool,
    },
    /// Standalone index.
    Index,
    /// Index set in declared order.
    Set,
    /// Positional or labelled axis.
    Axis,
    /// Mapping from source identities to logical coordinates.
    Indexer {
        /// Number of leading source axes.
        sources: usize,
        /// Positional correspondence with no table.
        direct: bool,
    },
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
        let crate::types::AxisInfo {
            extent,
            indices: members,
            role,
        } = a.describe();
        let keys = members
            .unwrap_or_default()
            .iter()
            .map(|i| i.describe().key.clone())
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
struct AttributeSpec {
    entity: crate::Entity,
    name: String,
    region: String,
    spec: Spec,
}
#[derive(Debug, Serialize, Deserialize, Clone)]
#[serde(deny_unknown_fields)]
struct Spec {
    attributes: Vec<AttributeSpec>,
    history: Vec<SourceAxes>,
    form: Form,
    properties: u8,
    declarations: Vec<(usize, u8)>,
    axes: Vec<AxisSpec>,
    dtype: String,
    width: u32,
    components: usize,
    entries: usize,
    layout: Layout,
    runs: bool,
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
    aliases: BTreeMap<String, String>,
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
    fields: Vec<(crate::Entity, String, Captured)>,
    spec: Spec,
    region: ImmutableRegion,
}
/// Named scientific objects that can participate in a consistent snapshot.
pub trait Capture {
    #[doc(hidden)]
    fn capture_type(&self) -> &'static str {
        std::any::type_name::<Self>()
    }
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
        Buffer::Uniform(x) if cfg!(target_endian = "little") => (
            Layout::Uniform,
            ImmutableRegion(Arc::new(Allocation::filled(1, *x)?)),
        ),
        Buffer::Sparse(bg, entries) => {
            let width = size_of::<Scalar<D, T>>();
            let n = entries
                .len()
                .checked_mul(width + 8)
                .and_then(|n| n.checked_add(width))
                .ok_or_else(|| Error::capacity("serialize"))?;
            let mut bytes = Draft::new(n)?;
            codec::append(&mut bytes, bg);
            for &(i, x) in entries.iter() {
                bytes.extend_from_slice(&(i as u64).to_le_bytes());
                codec::append(&mut bytes, &x);
            }
            (Layout::Sparse, ImmutableRegion(Arc::new(bytes.finish()?)))
        }
        Buffer::Dense(v) => {
            let mut bytes = Draft::new(size_of_val(&v[..]))?;
            for x in v.iter() {
                codec::append(&mut bytes, x)
            }
            (Layout::Dense, ImmutableRegion(Arc::new(bytes.finish()?)))
        }
        Buffer::Uniform(x) => {
            let mut bytes = Draft::new(size_of_val(x))?;
            codec::append(&mut bytes, x);
            (Layout::Uniform, ImmutableRegion(Arc::new(bytes.finish()?)))
        }
    };
    Ok(Captured {
        fields: Vec::new(),
        spec: Spec {
            attributes: Vec::new(),
            declarations: vec![],
            history: SourceAxes::record(source),
            form,
            properties,
            axes: axes.iter().map(AxisSpec::record).collect(),
            dtype: T::NAME.into(),
            width: T::FORMAT.bits(),
            components: D::COUNT,
            entries: storage.len,
            layout,
            runs: false,
            bytes: region.bytes().len(),
            digest: [0; 32],
        },
        region,
    })
}
// Identity roots have no numerical domain. Their axes share the same recorded
// namespace as every numerical and graph root in the snapshot.
fn encode_json(value: &impl Serialize) -> Result<Allocation<u8>> {
    // Measure variable-length payloads without retaining a second byte vector.
    struct Size(usize);
    impl std::io::Write for Size {
        fn write(&mut self, b: &[u8]) -> std::io::Result<usize> {
            self.0 = self
                .0
                .checked_add(b.len())
                .ok_or_else(|| std::io::Error::other("region too large"))?;
            Ok(b.len())
        }
        fn flush(&mut self) -> std::io::Result<()> {
            Ok(())
        }
    }
    let mut length = Size(0);
    serde_json::to_writer(&mut length, value).map_err(|e| format_error(e.to_string()))?;
    let mut data = Allocation::filled(length.0, 0u8)?;
    serde_json::to_writer(&mut data[..], value).map_err(|e| format_error(e.to_string()))?;
    Ok(data)
}

fn capture_metadata(form: Form, axes: &[Axis], payload: Allocation<u8>) -> Captured {
    Captured {
        fields: Vec::new(),
        spec: Spec {
            attributes: Vec::new(),
            form,
            history: vec![],
            properties: 0,
            declarations: vec![],
            axes: axes.iter().map(AxisSpec::record).collect(),
            dtype: String::new(),
            width: 0,
            components: 0,
            entries: 0,
            layout: Layout::Dense,
            runs: false,
            bytes: payload.len(),
            digest: [0; 32],
        },
        region: ImmutableRegion(Arc::new(payload)),
    }
}
impl Capture for crate::geometry::UnorderedPairs {
    fn capture(&self) -> Result<Captured> {
        let mut bytes = Draft::new(
            self.pairs
                .len()
                .checked_mul(16)
                .ok_or_else(|| Error::capacity("pairs"))?,
        )?;
        for &[i, j] in self.pairs.iter() {
            bytes.extend_from_slice(&(i as u64).to_le_bytes());
            bytes.extend_from_slice(&(j as u64).to_le_bytes());
        }
        Ok(capture_metadata(
            Form::UnorderedPairs,
            std::slice::from_ref(&self.axis),
            bytes.finish()?,
        ))
    }
}
fn restore_pairs(bytes: &[u8], axes: &[Axis]) -> Result<crate::geometry::UnorderedPairs> {
    let [axis] = axes else {
        return Err(format_error("expected one pair axis"));
    };
    let (rows, tail) = bytes.as_chunks::<16>();
    if !tail.is_empty() {
        return Err(format_error("truncated pair"));
    }
    let mut pairs = crate::storage::buffer(rows.len())?;
    for row in rows {
        let read = |bytes: &[u8]| {
            usize::try_from(u64::from_le_bytes(bytes.try_into().unwrap()))
                .map_err(|_| format_error("pair offset"))
        };
        pairs.push([read(&row[..8])?, read(&row[8..])?]);
    }
    crate::geometry::UnorderedPairs::restore(axis.clone(), pairs)
        .map_err(|_| format_error("invalid pair relation"))
}
impl Decode for crate::geometry::UnorderedPairs {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::UnorderedPairs {
            return Err(type_error("unordered pairs"));
        }
        restore_pairs(entry.region.bytes(), &entry.axes)
    }
}

fn capture_assignments<const N: usize>(
    family: &Family<crate::Index, N>,
    counted: [bool; N],
    width: u32,
    native: bool,
) -> Result<Captured> {
    let mut axes = family.data.axes.to_vec();
    axes.push(family.data.categories.clone());
    let mut bytes = Draft::new(
        family
            .data
            .ordinals
            .len()
            .checked_mul(8)
            .and_then(|x| x.checked_add(N))
            .ok_or_else(|| Error::capacity("assignments"))?,
    )?;
    bytes.extend(counted.map(u8::from));
    for &p in family.data.ordinals.iter() {
        bytes.extend_from_slice(&(p as u64).to_le_bytes())
    }
    Ok(capture_metadata(
        Form::Assignments { width, native },
        &axes,
        bytes.finish()?,
    ))
}
impl<const N: usize> Capture for Family<crate::Index, N> {
    fn capture(&self) -> Result<Captured> {
        capture_assignments(self, [false; N], 0, false)
    }
}
impl<C: DType, const N: usize> Capture for crate::statistics::CountedAssignment<C, N> {
    fn capture(&self) -> Result<Captured> {
        capture_assignments(
            &self.labels,
            self.counted,
            (size_of::<C::Word>() * 8) as u32,
            C::NAME == "Usize",
        )
    }
}
fn assignment_payload(
    axes: &[Axis],
    bytes: &[u8],
    width: u32,
    native: bool,
) -> Result<(Vec<usize>, Vec<usize>)> {
    let (category, a) = axes
        .split_last()
        .ok_or_else(|| format_error("missing category axis"))?;
    let (flags, ordinals) = bytes
        .split_at_checked(a.len())
        .ok_or_else(|| format_error("missing counted axes"))?;
    let (rows, tail) = ordinals.as_chunks::<8>();
    if a.is_empty()
        || category.set_id().is_none()
        || !tail.is_empty()
        || rows.len() != length(a)?
        || flags.iter().any(|&x| x > 1)
        || flags.contains(&1) != (width != 0)
        || !matches!(width, 0 | 8 | 16 | 32 | 64 | 128)
        || native && !matches!(width, 32 | 64)
    {
        return Err(format_error("invalid assignment declaration"));
    }
    let mut over = Vec::new();
    let mut group = 1usize;
    for (i, &flag) in flags.iter().enumerate() {
        if flag == 1 {
            over.push(i + 1);
            group = group
                .checked_mul(a[i].len)
                .ok_or_else(|| format_error("group capacity"))?
        }
    }
    if width != 0 && !a.iter().any(|x| x.len == 0) && group.checked_shr(width).unwrap_or(0) != 0 {
        return Err(format_error("count width"));
    }
    let mut values = buffer(rows.len())?;
    for &row in rows {
        let p = u64::from_le_bytes(row);
        if p >= category.len as u64 {
            return Err(format_error("invalid category ordinal"));
        }
        values.push(p as usize);
    }
    Ok((over, values))
}
fn decode_labels<const N: usize>(
    entry: &Entry,
    width: u32,
    native: bool,
) -> Result<(Family<crate::Index, N>, Vec<usize>)> {
    if entry.spec.form != (Form::Assignments { width, native }) || entry.axes.len() != N + 1 {
        return Err(type_error("assignment type"));
    }
    let (over, values) = assignment_payload(&entry.axes, entry.region.bytes(), width, native)?;
    Ok((
        Family::identities(
            std::array::from_fn(|i| entry.axes[i].clone()),
            entry.axes[N].clone(),
            values,
        )?,
        over,
    ))
}
impl<const N: usize> Decode for Family<crate::Index, N> {
    fn decode(entry: &Entry) -> Result<Self> {
        Ok(decode_labels(entry, 0, false)?.0)
    }
}
impl<C: DType, const N: usize> Decode for crate::statistics::CountedAssignment<C, N> {
    fn decode(entry: &Entry) -> Result<Self> {
        let crate::Format::Unsigned(width) = C::FORMAT else {
            return Err(type_error("unsigned counts required"));
        };
        let (labels, over) = decode_labels(entry, width, C::NAME == "Usize")?;
        Ok(Self::build(labels, over)?)
    }
}
fn weights_form<T: DType>() -> Form {
    Form::IntegerWeights {
        width: T::FORMAT.bits(),
        signed: matches!(T::FORMAT, crate::Format::Signed(_)),
        native: matches!(T::NAME, "Usize" | "Isize"),
    }
}
impl<T: DType> Capture for crate::random::IntegerWeights<T> {
    fn capture(&self) -> Result<Captured> {
        let n = self
            .weights
            .len()
            .checked_mul(size_of::<T::Word>())
            .and_then(|n| n.checked_add(size_of_val(&self.capacity)))
            .ok_or_else(|| Error::capacity("weights"))?;
        let mut bytes = Draft::new(n)?;
        bytes.extend_from_slice(&self.capacity.to_le_bytes());
        for x in self.weights.iter() {
            bytes.extend_from_slice(&T::bits(x.parts[0]).to_le_bytes()[..size_of::<T::Word>()]);
        }
        Ok(capture_metadata(
            weights_form::<T>(),
            std::slice::from_ref(&self.axis),
            bytes.finish()?,
        ))
    }
}
fn weight_payload(
    axes: &[Axis],
    bytes: &[u8],
    width: u32,
    signed: bool,
    native: bool,
) -> Result<(u128, Vec<u128>)> {
    let [axis] = axes else {
        return Err(format_error("weight axis"));
    };
    let (bound, values) = bytes
        .split_at_checked(16)
        .ok_or_else(|| format_error("mass capacity"))?;
    let capacity = u128::from_le_bytes(bound.try_into().unwrap());
    let step = (width / 8) as usize;
    if !matches!(width, 8 | 16 | 32 | 64 | 128)
        || native && !matches!(width, 32 | 64)
        || axis.len.checked_mul(step) != Some(values.len())
    {
        return Err(format_error("mass declaration"));
    }
    let mut rest = capacity;
    let mut table = buffer(axis.len)?;
    for bytes in values.chunks_exact(step) {
        let mut word = [0; 16];
        word[..step].copy_from_slice(bytes);
        let n = u128::from_le_bytes(word);
        if signed && n >> (width - 1) != 0 {
            return Err(format_error("negative mass"));
        }
        rest = rest
            .checked_sub(n)
            .ok_or_else(|| format_error("mass exceeds capacity"))?;
        table.push(n)
    }
    Ok((capacity, table))
}
impl<T: DType> Decode for crate::random::IntegerWeights<T> {
    fn decode(entry: &Entry) -> Result<Self> {
        let Form::IntegerWeights {
            width,
            signed,
            native,
        } = entry.spec.form
        else {
            return Err(type_error("integer weights"));
        };
        if entry.spec.form != weights_form::<T>()
            || matches!(T::FORMAT, crate::Format::Binary { .. })
        {
            return Err(type_error("weight dtype"));
        }
        let (capacity, values) =
            weight_payload(&entry.axes, entry.region.bytes(), width, signed, native)?;
        Self::build(
            entry.axes[0].clone(),
            values
                .into_iter()
                .map(|n| Scalar {
                    parts: [T::decode(n)],
                })
                .collect(),
            capacity,
        )
    }
}
impl Capture for crate::random::NativeStream {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(
            Form::NativeStream,
            &[],
            encode_json(self)?,
        ))
    }
}
fn native_from_bytes(bytes: &[u8]) -> Result<crate::random::NativeStream> {
    let stream: crate::random::NativeStream =
        serde_json::from_slice(bytes).map_err(|_| format_error("native stream"))?;
    stream
        .validate()
        .map_err(|_| format_error("native stream state"))?;
    Ok(stream)
}
impl Decode for crate::random::NativeStream {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::NativeStream {
            return Err(type_error("native stream"));
        }
        native_from_bytes(entry.region.bytes())
    }
}
impl Capture for crate::random::RandomStream {
    fn capture(&self) -> Result<Captured> {
        let state = encode_json(&self.describe())?;
        Ok(capture_metadata(Form::RandomStream, &self.axes()?, state))
    }
}
fn stream_from_bytes(bytes: &[u8], axes: Vec<Axis>) -> Result<crate::random::RandomStream> {
    let state = serde_json::from_slice(bytes).map_err(|_| format_error("random stream state"))?;
    crate::random::RandomStream::restore(state, axes)
        .map_err(|_| format_error("invalid random stream"))
}
impl Decode for crate::random::RandomStream {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::RandomStream {
            return Err(type_error("random stream"));
        }
        stream_from_bytes(entry.region.bytes(), entry.axes.clone())
    }
}
impl Capture for Axis {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(
            Form::Axis,
            std::slice::from_ref(self),
            Allocation::filled(0, 0u8)?,
        ))
    }
}
impl Capture for IndexSet {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(
            Form::Set,
            &[self.axis()],
            Allocation::filled(0, 0u8)?,
        ))
    }
}
impl Capture for crate::Index {
    fn capture(&self) -> Result<Captured> {
        Ok(capture_metadata(
            Form::Index,
            &[IndexSet::existing(vec![self.clone()])?.axis()],
            Allocation::filled(0, 0u8)?,
        ))
    }
}
impl<const N: usize, const S: usize> Capture for crate::Indexer<N, S> {
    fn capture(&self) -> Result<Captured> {
        let crate::types::IndexerInfo { source, target, .. } = self.describe();
        let mut axes = source.to_vec();
        axes.extend_from_slice(target);
        let pairs = self.record();
        let direct = pairs.is_none();
        let mut payload = Draft::new(
            pairs
                .as_ref()
                .map_or(0, Vec::len)
                .checked_mul(16)
                .ok_or_else(|| Error::capacity("indexer"))?,
        )?;
        for (a, b) in pairs.unwrap_or_default() {
            payload.extend_from_slice(&(a as u64).to_le_bytes());
            payload.extend_from_slice(&(b as u64).to_le_bytes());
        }
        let mut root = capture_metadata(
            Form::Indexer { sources: S, direct },
            &axes,
            payload.finish()?,
        );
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
        let mut captured = capture_storage(
            &self.data.storage,
            &self.data.axes,
            family_form::<M>()?,
            0,
            self.data.lineage.as_deref(),
        )?;
        captured.spec.declarations = self.declarations.record();
        Ok(captured)
    }
}
impl<D: Domain, T: DType, const N: usize> Capture for View<'_, D, T, N> {
    fn capture(&self) -> Result<Captured> {
        let n = length(&self.plan.axes)?;
        let mut data = Draft::new(n)?;
        data.extend((0..n).map(|i| self.get(i)));
        capture_storage(
            &Storage::allocated(crate::runtime::Owner::fresh(), data.finish()?),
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

/// A graph records its declared type separately from the current incidence list.
/// Attribute tensors keep separate immutable regions and the same set namespace.
fn graph_form<D: crate::graph::Direction, A: crate::graph::Arity>() -> Form {
    Form::Graph {
        directed: D::allows(true),
        undirected: D::allows(false),
        binary: A::BINARY,
        comparison: None,
    }
}
impl<D: crate::graph::Direction, A: crate::graph::Arity> Capture for crate::Graph<D, A> {
    fn capture(&self) -> Result<Captured> {
        let r = self.records();
        let occurrences = r.set(crate::Entity::Incidences)?;
        let axes = [r.vertices.axis(), r.edges.axis(), occurrences.axis()];
        let mut entries = Vec::new();
        for i in &r.incidences {
            entries.push((
                r.vertices.position(&i.vertex)?,
                r.edges.position(&i.edge)?,
                i.role,
                i.position,
            ));
        }
        let bytes = encode_json(&entries)?;
        let mut capture = capture_metadata(graph_form::<D, A>(), &axes, bytes);
        for ((entity, name), value) in &r.attributes {
            capture
                .fields
                .push((*entity, name.clone(), value.capture()?));
        }
        Ok(capture)
    }
}

/// A restored graph attribute can have arbitrary tensor order. Delay Rust type
/// binding until the caller supplies its first matching typed attribute key.
pub(crate) struct EncodedField(Entry);
impl std::fmt::Debug for EncodedField {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.debug_struct("EncodedField")
            .field("dtype", &self.0.spec.dtype)
            .field("axes", &self.0.axes)
            .finish()
    }
}
impl EncodedField {
    pub(crate) fn get<D: Domain, T: DType, const N: usize>(&self) -> Result<&Tensor<D, T, N>> {
        self.0.typed()
    }
    pub(crate) fn working<D: Domain, T: DType, const N: usize>(&self) -> Result<Tensor<D, T, N>> {
        self.0.tensor(Form::Tensor)
    }
}
impl Capture for EncodedField {
    fn capture(&self) -> Result<Captured> {
        let mut spec = self.0.spec.clone();
        spec.runs = false;
        spec.bytes = self.0.region.bytes().len();
        // The restored axes use the current namespace. The original numbers have
        // meaning only within the original manifest.
        spec.axes = self.0.axes.iter().map(AxisSpec::record).collect();
        spec.history = SourceAxes::record(self.0.lineage.as_deref());
        Ok(Captured {
            spec,
            region: self.0.region.clone(),
            fields: vec![],
        })
    }
}
impl crate::graph::Attribute for EncodedField {
    fn duplicate(&self) -> Result<Box<dyn crate::graph::Attribute>> {
        Ok(Box::new(Self(Entry {
            graph: None,
            axes: self.0.axes.clone(),
            lineage: self.0.lineage.clone(),
            spec: self.0.spec.clone(),
            region: self.0.region.clone(),
            value: OnceLock::new(),
        })))
    }
    fn validate(&self, set: &IndexSet) -> Result<()> {
        set.axis().pair(
            self.0
                .axes
                .first()
                .ok_or_else(|| format_error("missing attribute axis"))?,
        )?;
        Ok(())
    }
    fn component_type(&self) -> (usize, &str, usize) {
        (
            self.0.spec.components,
            &self.0.spec.dtype,
            self.0.axes.len(),
        )
    }
}
fn axis_set(axis: &Axis) -> Result<IndexSet> {
    let id = axis
        .set_id()
        .ok_or_else(|| format_error("expected graph index set"))?;
    IndexSet::with_id(
        id,
        axis.describe()
            .indices
            .unwrap()
            .iter()
            .map(|i| i.describe().key.clone()),
    )
}
impl Snapshot {
    /// Validate all entity references before an attribute can be accessed.
    fn bind_entry(
        &self,
        spec: &Spec,
        region: ImmutableRegion,
        ids: &mut HashMap<u64, ObjectId>,
    ) -> Result<Entry> {
        let region = codec::unpack(spec, &region)?;
        let axes = spec
            .axes
            .iter()
            .map(|a| a.recover(ids))
            .collect::<Result<Vec<_>>>()?;
        let lineage = SourceAxes::recover(&spec.history, spec.entries, ids)?;
        let graph = if let Form::Graph {
            directed,
            undirected,
            binary,
            comparison,
        } = spec.form
        {
            let vertices = axis_set(&axes[0])?;
            let edges = axis_set(&axes[1])?;
            let occurrences = axis_set(&axes[2])?;
            let rows: Vec<(usize, usize, crate::Endpoint, usize)> =
                serde_json::from_slice(region.bytes())
                    .map_err(|_| format_error("graph incidence list"))?;
            if rows.len() != occurrences.members().len() {
                return Err(format_error("graph incidence count"));
            }
            let mut incidences = Vec::new();
            for ((v, e, role, position), index) in rows.into_iter().zip(occurrences.members()) {
                incidences.push(crate::Incidence {
                    index: index.clone(),
                    role,
                    position,
                    vertex: vertices
                        .members()
                        .get(v)
                        .ok_or_else(|| format_error("unknown vertex"))?
                        .clone(),
                    edge: edges
                        .members()
                        .get(e)
                        .ok_or_else(|| format_error("unknown edge"))?
                        .clone(),
                });
            }
            let mut records = crate::GraphRecords::new(vertices, edges, incidences);
            records.occurrence_set = occurrences.id;
            for a in &spec.attributes {
                let part = self
                    .parts
                    .regions
                    .get(&a.region)
                    .ok_or_else(|| integrity(&a.region))?;
                let child = self.bind_entry(&a.spec, part.clone(), ids)?;
                if records
                    .attributes
                    .insert((a.entity, a.name.clone()), Box::new(EncodedField(child)))
                    .is_some()
                {
                    return Err(format_error("duplicate graph attribute"));
                }
            }
            match (directed, undirected, binary) {
                (true, false, true) => records.validate::<crate::Directed, crate::Binary>()?,
                (true, false, false) => records.validate::<crate::Directed, crate::Hyper>()?,
                (false, true, true) => records.validate::<crate::Undirected, crate::Binary>()?,
                (false, true, false) => records.validate::<crate::Undirected, crate::Hyper>()?,
                (true, true, true) => records.validate::<crate::Mixed, crate::Binary>()?,
                (true, true, false) => records.validate::<crate::Mixed, crate::Hyper>()?,
                _ => return Err(format_error("invalid graph direction")),
            }
            if let Some(order) = comparison {
                order.unique(&records)?;
            }
            Some(records)
        } else {
            None
        };
        Ok(Entry {
            graph,
            spec: spec.clone(),
            axes,
            lineage,
            region,
            value: OnceLock::new(),
        })
    }
}
impl<
    D: crate::graph::Direction + Send + Sync + 'static,
    A: crate::graph::Arity + Send + Sync + 'static,
> Decode for crate::Graph<D, A>
{
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != graph_form::<D, A>() {
            return Err(type_error("graph directionality or arity"));
        }
        let records = entry
            .graph
            .as_ref()
            .ok_or_else(|| format_error("missing graph records"))?
            .duplicate()?;
        Self::new(records, crate::Interpretation::RECORDS)
    }
}

impl<D: crate::graph::Direction, A: crate::graph::Arity> Capture
    for crate::graph::EndpointMap<D, A>
{
    fn capture(&self) -> Result<Captured> {
        let mut captured = self.graph().capture()?;
        if let Form::Graph { comparison, .. } = &mut captured.spec.form {
            *comparison = Some(self.order());
        }
        Ok(captured)
    }
}

impl<
    D: crate::graph::Direction + Send + Sync + 'static,
    A: crate::graph::Arity + Send + Sync + 'static,
> Decode for crate::graph::EndpointMap<D, A>
{
    fn decode(entry: &Entry) -> Result<Self> {
        let Form::Graph {
            directed,
            undirected,
            binary,
            comparison: Some(order),
        } = entry.spec.form
        else {
            return Err(type_error("endpoint map comparison"));
        };
        if (directed, undirected, binary) != (D::allows(true), D::allows(false), A::BINARY) {
            return Err(type_error("endpoint map directionality or arity"));
        }
        let records = entry
            .graph
            .as_ref()
            .ok_or_else(|| format_error("missing graph records"))?
            .duplicate()?;
        Ok(Self::new(
            crate::Graph::new(records, crate::Interpretation::RECORDS)?,
            order,
        )?)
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
    compression: Compression,
}
impl From<Purpose> for Encoding<'_> {
    fn from(purpose: Purpose) -> Self {
        Self {
            purpose,
            previous: None,
            compression: Compression::AUTOMATIC,
        }
    }
}
impl<'a> From<(Purpose, &'a Snapshot)> for Encoding<'a> {
    fn from((purpose, previous): (Purpose, &'a Snapshot)) -> Self {
        Self {
            purpose,
            previous: Some(previous),
            compression: Compression::AUTOMATIC,
        }
    }
}
impl From<(Purpose, Compression)> for Encoding<'_> {
    fn from((purpose, compression): (Purpose, Compression)) -> Self {
        Self {
            purpose,
            compression,
            previous: None,
        }
    }
}
impl<'a> From<(Purpose, Compression, &'a Snapshot)> for Encoding<'a> {
    fn from((purpose, compression, previous): (Purpose, Compression, &'a Snapshot)) -> Self {
        Self {
            purpose,
            compression,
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
        Runtime::active()?;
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
            let mut roots = BTreeMap::new();
            let mut regions = BTreeMap::new();
            let reserved: HashSet<_> = self.roots.keys().cloned().collect();
            let mut next = 0usize;
            let mut aliases = BTreeMap::new();
            let mut seen = HashMap::new();
            for (name, source) in self.roots {
                // The dataset holds every borrow live. Addresses are local to this capture
                // and leave no trace in the manifest. A wrapper and its first field may
                // share an address, so also distinguish their source types.
                let binding = (
                    source.capture_type(),
                    std::ptr::from_ref(source).cast::<()>(),
                );
                if let Some(primary) = seen.get(&binding) {
                    aliases.insert(name, String::clone(primary));
                    continue;
                }
                seen.insert(binding, name.clone());
                let Captured {
                    mut spec,
                    region,
                    fields,
                } = source.capture()?;
                for (entity, field_name, mut child) in fields {
                    let part = loop {
                        next += 1;
                        let part = format!("attribute-{next}");
                        if !reserved.contains(&part) {
                            break part;
                        }
                    };
                    child.region = codec::pack(&mut child.spec, child.region, &options)?;
                    child.spec.digest = checksum(child.region.bytes());
                    regions.insert(part.clone(), child.region);
                    spec.attributes.push(AttributeSpec {
                        entity,
                        name: field_name,
                        region: part,
                        spec: child.spec,
                    });
                }
                let region = codec::pack(&mut spec, region, &options)?;
                let previous = options.previous.filter(|s| {
                    s.schema.roots.contains_key(&name)
                        && s.parts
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
                aliases,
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

/// Caller-supplied immutable data and the roots to bind. Passing just the parts
/// requires a complete snapshot. A tuple can request a smaller set.
pub struct Import<'a>(Parts, Roots<'a>);
impl From<Parts> for Import<'_> {
    fn from(parts: Parts) -> Self {
        Self(parts, Roots::ALL)
    }
}
impl<'a> From<(Parts, Roots<'a>)> for Import<'a> {
    fn from((parts, roots): (Parts, Roots<'a>)) -> Self {
        Self(parts, roots)
    }
}

/// A verified snapshot with no I/O or background activity.
#[derive(Debug)]
pub struct Snapshot {
    parts: Parts,
    schema: Manifest,
}
/// Inspect a protected root without constructing the numerical object.
#[derive(Debug)]
pub struct RootInfo<'a> {
    /// Primary region name. Aliases of one root have the same region.
    pub region: &'a str,
    /// The object and all its dependencies have been supplied and checked.
    pub available: bool,
    /// Whether this numerical region uses lossless repeated-value packets.
    pub compressed: bool,
    /// Exact encoded byte count of this root.
    pub encoded_bytes: usize,
    /// Declared object form.
    pub form: Form,
    /// Ordered extents. Graphs list vertex, edge and incidence counts.
    pub shape: Vec<usize>,
    /// Optional user-assigned name on each axis.
    pub roles: Vec<Option<&'a str>>,
    /// Component encoding for numerical objects.
    pub dtype: Option<&'a str>,
    /// Number of real components per entry. Nonnumerical roots have none.
    pub components: usize,
    /// Declared mathematical properties for a matrix.
    pub properties: Option<Property>,
    /// Digest of the root region. The manifest binds its interpretation and dependencies.
    pub digest: ManifestDigest,
    /// Graph attribute name, entity set and required region.
    pub attributes: Vec<(&'a str, crate::Entity, &'a str)>,
}
/// Read-only description of the manifest and its named objects.
#[derive(Debug)]
pub struct SnapshotInfo<'a> {
    /// Current data contract label.
    pub version: &'a str,
    /// Identity within the encoding process.
    pub identity: u64,
    /// Archive or checkpoint purpose.
    pub purpose: Purpose,
    /// Exact descriptive metadata from the caller.
    pub metadata: &'a Metadata,
    /// Protected roots indexed by their caller-provided names.
    pub roots: BTreeMap<&'a str, RootInfo<'a>>,
}
/// Amount of data covered by an integrity check.
#[derive(Debug)]
pub struct Verification {
    /// Number of distinct objects verified, counting aliases once.
    pub objects: usize,
    /// Number of payload regions checked, including dependencies.
    pub regions: usize,
    /// Number of region bytes checked.
    pub bytes: usize,
}
impl Spec {
    /// Validate lengths, encodings and sparse coverage before binding any typed object.
    fn validate(&self, bytes: &[u8]) -> Result<()> {
        if !self.declarations.is_empty() {
            if self.form != Form::Matrices || self.axes.len() < 3 {
                return Err(format_error("unexpected member declarations"));
            }
            let n = self.axes[..self.axes.len() - 2]
                .iter()
                .try_fold(1usize, |n, a| n.checked_mul(a.extent))
                .ok_or_else(|| format_error("membership overflow"))?;
            let mut last = None;
            for &(i, bits) in &self.declarations {
                if i >= n
                    || last.is_some_and(|j| i <= j)
                    || bits == 0
                    || bits & !Property::KNOWN != 0
                {
                    return Err(format_error("invalid member declaration"));
                }
                last = Some(i);
            }
        }
        if matches!(self.form, Form::Graph { .. }) {
            if self.axes.len() != 3
                || self.axes.iter().any(|a| a.set.is_none())
                || self.components != 0
                || self.width != 0
                || self.properties != 0
                || !self.dtype.is_empty()
                || self.entries != 0
                || !self.history.is_empty()
                || self.layout != Layout::Dense
            {
                return Err(format_error("graph declaration"));
            }
            return Ok(());
        }
        if !self.attributes.is_empty() {
            return Err(format_error("attributes require a graph root"));
        }
        SourceAxes::recover(&self.history, self.entries, &mut HashMap::new())?;
        if matches!(
            self.form,
            Form::Index
                | Form::Set
                | Form::Axis
                | Form::UnorderedPairs
                | Form::RandomStream
                | Form::NativeStream
                | Form::Assignments { .. }
                | Form::IntegerWeights { .. }
                | Form::Indexer { .. }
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
            if self.form == Form::UnorderedPairs {
                if self.entries != 0 || !self.history.is_empty() {
                    return Err(format_error("pair declaration"));
                }
                restore_pairs(bytes, &axes)?;
                return Ok(());
            }
            if let Form::IntegerWeights {
                width,
                signed,
                native,
            } = self.form
            {
                if self.entries != 0 || !self.history.is_empty() {
                    return Err(format_error("integer weights declaration"));
                }
                weight_payload(&axes, bytes, width, signed, native)?;
                return Ok(());
            }
            if let Form::Assignments { width, native } = self.form {
                if self.entries != 0 || !self.history.is_empty() {
                    return Err(format_error("identity family declaration"));
                }
                assignment_payload(&axes, bytes, width, native)?;
                return Ok(());
            }
            if self.form == Form::NativeStream {
                if !axes.is_empty() || self.entries != 0 || !self.history.is_empty() {
                    return Err(format_error("native stream declaration"));
                }
                native_from_bytes(bytes)?;
                return Ok(());
            }
            if self.form == Form::RandomStream {
                if self.entries != 0 || !self.history.is_empty() {
                    return Err(format_error("random stream declaration"));
                }
                stream_from_bytes(bytes, axes)?;
                return Ok(());
            }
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
        if !valid
            || self.properties & !Property::KNOWN != 0
            || self.form != Form::Matrix && self.properties != 0
        {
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
    /// Validate a manifest with all its regions, or pass `(parts, Roots::Named(...))`
    /// to check and retain only the selected objects and their dependencies.
    pub fn from_parts<'a>(source: impl Into<Import<'a>>) -> Result<Self> {
        let Import(parts, requested) = source.into();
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
            let mut known: HashSet<_> = schema.roots.keys().collect();
            for (alias, primary) in &schema.aliases {
                if alias.is_empty()
                    || !schema.roots.contains_key(primary)
                    || schema.roots.contains_key(alias)
                {
                    return Err(format_error("invalid alias or missing primary root"));
                }
            }
            for a in schema.roots.values().flat_map(|r| &r.attributes) {
                if a.name.is_empty()
                    || a.region.is_empty()
                    || schema.aliases.contains_key(&a.region)
                    || !known.insert(&a.region)
                    || a.spec.form != Form::Tensor
                {
                    return Err(format_error("graph attribute declaration"));
                }
            }
            if parts.regions.keys().any(|name| !known.contains(name)) {
                return Err(format_error("unreferenced region"));
            }
            let mut snapshot = Self { parts, schema };
            snapshot.check(&requested)?;
            if let Roots::Named(_) = requested {
                let mut needed = HashSet::new();
                for name in snapshot.names(&requested)?.into_values() {
                    if needed.insert(name.to_owned()) {
                        for a in &snapshot.schema.roots[name].attributes {
                            needed.insert(a.region.clone());
                        }
                    }
                }
                // Never expose or reuse supplied bytes outside the verified dependency set.
                snapshot
                    .parts
                    .regions
                    .retain(|name, _| needed.contains(name));
            }
            Ok(snapshot)
        })
    }
    fn bindings(&self) -> impl Iterator<Item = (&str, &str)> {
        let primary = self
            .schema
            .roots
            .keys()
            .map(|name| (name.as_str(), name.as_str()));
        primary.chain(
            self.schema
                .aliases
                .iter()
                .map(|(alias, name)| (alias.as_str(), name.as_str())),
        )
    }
    /// Inspect types, extents, properties and dependencies without decoding payloads.
    pub fn describe(&self) -> SnapshotInfo<'_> {
        let roots = self
            .bindings()
            .map(|(name, region)| {
                let s = &self.schema.roots[region];
                (
                    name,
                    RootInfo {
                        region,
                        available: self.parts.regions.contains_key(region),
                        form: s.form,
                        compressed: s.runs,
                        encoded_bytes: s.bytes,
                        shape: s.axes.iter().map(|a| a.extent).collect(),
                        roles: s.axes.iter().map(|a| a.role.as_deref()).collect(),
                        dtype: (s.components != 0).then_some(s.dtype.as_str()),
                        components: s.components,
                        properties: (s.form == Form::Matrix).then_some(Property(s.properties)),
                        digest: s.digest,
                        attributes: s
                            .attributes
                            .iter()
                            .map(|a| (a.name.as_str(), a.entity, a.region.as_str()))
                            .collect(),
                    },
                )
            })
            .collect();
        SnapshotInfo {
            version: &self.schema.version,
            identity: self.schema.identity,
            purpose: self.schema.purpose,
            metadata: &self.schema.metadata,
            roots,
        }
    }
    fn names<'a>(&'a self, roots: &Roots<'_>) -> Result<BTreeMap<&'a str, &'a str>> {
        match roots {
            Roots::ALL => Ok(self.bindings().collect()),
            Roots::Named(names) => {
                if names.is_empty() {
                    return Err(format_error("select at least one root"));
                }
                let mut result = BTreeMap::new();
                for &name in *names {
                    let (key, primary) =
                        if let Some((alias, primary)) = self.schema.aliases.get_key_value(name) {
                            (alias, primary)
                        } else {
                            let (key, _) = self
                                .schema
                                .roots
                                .get_key_value(name)
                                .ok_or_else(|| missing(name))?;
                            (key, key)
                        };
                    if result.insert(key.as_str(), primary.as_str()).is_some() {
                        return Err(format_error("duplicate root request"));
                    }
                }
                Ok(result)
            }
        }
    }
    fn check(&self, roots: &Roots<'_>) -> Result<Verification> {
        let names: std::collections::BTreeSet<_> = self.names(roots)?.into_values().collect();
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
            spec.validate(codec::unpack(spec, region)?.bytes())?;
            for attr in &spec.attributes {
                let region = self
                    .parts
                    .regions
                    .get(&attr.region)
                    .ok_or_else(|| integrity(&attr.region))?;
                let payload = region.bytes();
                if payload.len() != attr.spec.bytes || checksum(payload) != attr.spec.digest {
                    return Err(integrity(&attr.region));
                }
                attr.spec
                    .validate(codec::unpack(&attr.spec, region)?.bytes())?;
                bytes = bytes
                    .checked_add(payload.len())
                    .ok_or_else(|| Error::capacity("verify"))?;
            }
            if matches!(spec.form, Form::Graph { .. }) {
                self.bind_entry(spec, region.clone(), &mut HashMap::new())?;
            }
            bytes = bytes
                .checked_add(data.len())
                .ok_or_else(|| Error::capacity("verify"))?;
        }
        Ok(Verification {
            objects: names.len(),
            regions: names
                .iter()
                .map(|name| 1 + self.schema.roots[*name].attributes.len())
                .sum(),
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
                let bindings = self.names(&roots)?;
                for &name in bindings.values() {
                    if objects.contains_key(name) {
                        continue;
                    }
                    let entry = self.bind_entry(
                        &self.schema.roots[name],
                        self.parts
                            .regions
                            .get(name)
                            .ok_or_else(|| integrity(name))?
                            .clone(),
                        &mut ids,
                    )?;
                    objects.insert(name.to_owned(), entry);
                }
                Ok(Restored {
                    names: bindings
                        .into_iter()
                        .map(|(k, v)| (k.to_owned(), v.to_owned()))
                        .collect(),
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
    graph: Option<crate::GraphRecords>,
    spec: Spec,
    axes: Vec<Axis>,
    lineage: Option<Arc<Lineage>>,
    region: ImmutableRegion,
    value: OnceLock<Box<dyn Any + Send + Sync>>,
}
impl Entry {
    fn typed<T: Decode>(&self) -> Result<&T> {
        if self.value.get().is_none() {
            let value = T::decode(self)?;
            self.value.get_or_init(|| Box::new(value));
        }
        self.value
            .get()
            .and_then(|v| v.downcast_ref())
            .ok_or_else(|| type_error("different requested type"))
    }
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
            // The verified descriptor fixes the byte width of each component.
            Scalar::<D, T> {
                parts: D::array(|i| {
                    let mut word = [0u8; 16];
                    word[..w].copy_from_slice(&chunk[i * w..(i + 1) * w]);
                    T::decode(u128::from_le_bytes(word))
                }),
            }
        };
        let data = match spec.layout {
            Layout::Uniform => Buffer::Uniform(scalar(bytes)),
            Layout::Dense => {
                let region: Arc<dyn Any + Send + Sync> = self.region.0.clone();
                if let Ok(existing) = region.downcast::<Allocation<Scalar<D, T>>>() {
                    Buffer::Dense(existing)
                } else {
                    let mut values = Draft::new(spec.entries)?;
                    for word in bytes.chunks_exact(width) {
                        values.push(scalar(word))
                    }
                    Buffer::Dense(Arc::new(values.finish()?))
                }
            }
            Layout::Sparse => {
                let mut entries = Draft::new((bytes.len() - width) / (width + 8))?;
                for item in bytes[width..].chunks_exact(width + 8) {
                    let index = usize::try_from(u64::from_le_bytes(item[..8].try_into().unwrap()))
                        .map_err(|_| format_error("sparse index width"))?;
                    entries.push((index, scalar(&item[8..])));
                }
                Buffer::Sparse(
                    scalar(&bytes[..width]),
                    Box::new(crate::storage::Entries::allocated(entries.finish()?)),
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
                .indices
                .unwrap()
                .iter()
                .map(|i| i.describe().key.clone()),
        )
    }
}
impl Decode for crate::Index {
    fn decode(entry: &Entry) -> Result<Self> {
        if entry.spec.form != Form::Index {
            return Err(type_error("expected index"));
        }
        Ok(entry.axes[0].describe().indices.unwrap()[0].clone())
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
        let result = Self::wrap(entry.tensor(family_form::<M>()?)?);
        result
            .recheck(&entry.spec.declarations, true)
            .map_err(|_| format_error("inconsistent member declaration"))?;
        Ok(result)
    }
}

/// A validated root collection. All reconstructed objects share a single index namespace.
pub struct Restored {
    names: BTreeMap<String, String>,
    objects: BTreeMap<String, Entry>,
    access: Restore,
    /// Preserved caller metadata.
    pub metadata: Metadata,
}
impl Restored {
    /// Request an exact type. A mismatch never consumes a root or casts its values.
    pub fn get<T: Decode>(&self, name: &str) -> Result<&T> {
        let entry = self
            .names
            .get(name)
            .and_then(|primary| self.objects.get(primary))
            .ok_or_else(|| missing(name))?;
        entry.typed()
    }
    /// Transfer the object behind all its names. Retain every binding on failure.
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
            .remove(&self.names[name])
            .expect("root checked before transfer");
        Ok(*entry
            .value
            .into_inner()
            .expect("typed root")
            .downcast::<T>()
            .expect("type already checked"))
    }
}
