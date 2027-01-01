//! SplitMix64 v1 stream assignment for paired studies.
use super::*;
use crate::serialization::{Dataset, Metadata, Purpose, Restore, Roots, Snapshot};
use std::collections::BTreeMap;

/// One study case and replicate. Equal group and replicate share a seed.
#[derive(Clone, Copy, Debug)]
pub struct Replicate<'a> {
    /// Case name.
    pub case: &'a str,
    /// Stable replicate identifier.
    pub replicate: u64,
    /// Named common-random-number group. None gives an independent stream.
    pub group: Option<&'a str>,
}
/// Validated assignments. Keep the root and input assignments with the experiment record.
pub struct Experiment {
    root: u64,
    assignments: Record,
}
fn id(label: &str) -> Result<u64> {
    if label.is_empty() || label.trim() != label || label.chars().any(char::is_control) {
        return Err(invalid("invalid experiment name"));
    }
    Ok(label.bytes().fold(0xcbf29ce484222325u64, |h, b| {
        (h ^ u64::from(b)).wrapping_mul(0x100000001b3)
    }))
}
impl Experiment {
    /// Reject repeated cases at one replicate, inconsistent pairing and hash collisions.
    /// The root must be fixed. Assignment is independent of declaration order.
    pub fn splitmix64(root: Seed, streams: &[Replicate<'_>]) -> Result<Self> {
        let root = root.0.ok_or_else(|| invalid("a fixed root is required"))?;
        if streams.is_empty() {
            return Err(invalid("empty study"));
        }
        let mut assignments = BTreeMap::new();
        let mut names = BTreeMap::new();
        let mut owners = BTreeMap::new();
        let prefix = Prefix::new(root, &[], 0, 0);
        let purpose = id("staged_math.experiment.stream.v1")?;
        for &Replicate {
            case,
            replicate,
            group,
        } in streams
        {
            id(case)?;
            let tag = u64::from(group.is_some());
            let label = group.unwrap_or(case);
            let key = id(label)?;
            if names.insert((tag, key), label).is_some_and(|x| x != label) {
                return Err(invalid("stream namespace collision"));
            }
            let (old, seeds) = assignments
                .entry(case.to_owned())
                .or_insert_with(|| (group.map(str::to_owned), BTreeMap::new()));
            if old.as_deref() != group {
                return Err(invalid("inconsistent pairing"));
            }
            let mut w = prefix.words([0; 3]);
            w.split(root, 0, purpose, Component(tag, key, replicate));
            let seed = w.bits(64)? as u64;
            let owner = (tag, key, replicate);
            if seeds.insert(replicate, seed).is_some()
                || owners.insert(seed, owner).is_some_and(|x| x != owner)
            {
                return Err(invalid("duplicate stream or seed collision"));
            }
        }
        Ok(Self { root, assignments })
    }
    /// Open a fresh indexed stream for a declared case and replicate.
    pub fn stream(&self, case: &str, replicate: u64) -> Result<RandomStream> {
        let seed = *self
            .assignments
            .get(case)
            .and_then(|(_, s)| s.get(&replicate))
            .ok_or_else(|| invalid("missing replicate"))?;
        RandomStream::new(generator::Generator::INDEXED_SPLITMIX64.seeded(Seed::fixed(seed)))
    }
}

type Record = BTreeMap<String, (Option<String>, BTreeMap<u64, u64>)>;
impl Experiment {
    /// Capture the root and complete pairing table as one checked dataset.
    pub fn checkpoint(&self) -> Result<Snapshot> {
        let root = crate::analysis::r::<crate::U64>(self.root);
        let encoded = serde_json::to_string(&self.assignments)
            .map_err(|_| invalid("cannot encode assignments"))?;
        Dataset::new(
            [("root", &root)],
            Metadata::from([("splitmix64-v1".into(), encoded)]),
        )?
        .serialize(Purpose::CHECKPOINT)
    }
    /// Re-derive all seeds and check them against the captured assignments.
    pub fn restore(snapshot: &Snapshot) -> Result<Self> {
        let data = snapshot.deserialize(Roots::ALL, Restore::READ)?;
        let root = data.get::<Scalar<Real, crate::U64>>("root")?.parts[0];
        let header = snapshot.describe();
        let table = header
            .metadata
            .get("splitmix64-v1")
            .ok_or_else(|| invalid("missing experiment assignments"))?;
        let rows: Record =
            serde_json::from_str(table).map_err(|_| invalid("invalid experiment record"))?;
        let mut assignments = Vec::new();
        for (case, (group, values)) in &rows {
            for &replicate in values.keys() {
                assignments.push(Replicate {
                    case,
                    group: group.as_deref(),
                    replicate,
                })
            }
        }
        let candidate = Self::splitmix64(Seed::fixed(root), &assignments)?;
        if candidate.assignments != rows {
            return Err(invalid("non-reproducible assignments"));
        }
        Ok(candidate)
    }
}
