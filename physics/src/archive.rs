//! Canonical motion state. The caller owns storage, model declarations and scheduling.
use super::*;
use wishbone::{random::RandomStream, serialization::*};

impl<T: Precision, const N: usize> Motion<T, N> {
    /// Serialize position, velocity, mass, participation, time, event index and
    /// random stream together. Model parameters belong to the experiment record.
    pub fn checkpoint(&self, stream: &RandomStream) -> Result<Snapshot> {
        let rows = Axis::new(self.particles.len(), None, Some("particle"))?;
        let components = Axis::new(N, None, Some("component"))?;
        let matrix = |column: fn(&Particle<T, N>) -> Point<T, N>| {
            let values: Vec<_> = self.particles.iter().flat_map(column).collect();
            Matrix::new(
                rows.clone(),
                components.clone(),
                Values(values),
                Property::GENERAL,
            )
        };
        let positions = matrix(|p| p.position)?;
        let velocities = matrix(|p| p.velocity)?;
        let masses = Vector::<Real, T>::new(
            rows.clone(),
            Values(self.particles.iter().map(|p| p.mass.0).collect::<Vec<_>>()),
        )?;
        let mobile = scalar!(Real, U8, 1)?;
        let fixed = scalar!(Real, U8, 2)?;
        let status = Vector::<Real, U8>::new(
            rows,
            Values(
                self.particles
                    .iter()
                    .map(|p| match p.status {
                        Status::Inactive => zero(),
                        Status::Mobile => mobile,
                        Status::Rigid => fixed,
                    })
                    .collect::<Vec<_>>(),
            ),
        )?;
        let meta = Metadata::from([
            ("model".into(), "motion-0.0.1".into()),
            ("step".into(), self.step.to_string()),
        ]);
        Dataset::new(
            [
                ("positions", &positions),
                ("velocities", &velocities),
                ("masses", &masses),
                ("status", &status),
                ("time", &self.time),
                ("stream", stream),
            ],
            meta,
        )?
        .serialize(Purpose::CHECKPOINT)
    }
    /// Verify and restore an exact dtype, component count, model schema and random stream.
    pub fn restore(snapshot: &Snapshot) -> Result<(Self, RandomStream)> {
        let mut restored = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
        let header = snapshot.describe();
        require(
            header.purpose == Purpose::CHECKPOINT
                && header.metadata.get("model").map(String::as_str) == Some("motion-0.0.1"),
            "motion checkpoint required",
        )?;
        let step = header
            .metadata
            .get("step")
            .and_then(|v| v.parse::<u64>().ok())
            .ok_or_else(|| invalid("invalid motion clock"))?;
        let x = restored.take::<Matrix<Real, T>>("positions")?;
        let v = restored.take::<Matrix<Real, T>>("velocities")?;
        let mass = restored.take::<Vector<Real, T>>("masses")?;
        let status = restored.take::<Vector<Real, U8>>("status")?;
        let axes = x.describe().tensor.axes;
        let n = axes[0].describe().0;
        require(
            axes == [
                Axis::new(n, None, Some("particle"))?,
                Axis::new(N, None, Some("component"))?,
            ] && v.describe().tensor.axes == axes
                && mass.describe().axes[0] == axes[0]
                && status.describe().axes[0] == axes[0],
            "motion checkpoint axes",
        )?;
        let mut particles = Vec::with_capacity(n);
        for i in 1..=n {
            let mut position = [zero(); N];
            let mut velocity = [zero(); N];
            for k in 0..N {
                position[k] = x.read_component(Canonical([i, k + 1]))?;
                velocity[k] = v.read_component(Canonical([i, k + 1]))?;
            }
            let code = status.read_component(Flat(i))?;
            let status = if code == zero() {
                Status::Inactive
            } else if code == one() {
                Status::Mobile
            } else if code == scalar!(Real, U8, 2)? {
                Status::Rigid
            } else {
                return Err(invalid("invalid particle status"));
            };
            particles.push(Particle {
                position,
                velocity,
                status,
                mass: Mass::new(mass.read_component(Flat(i))?)?,
            });
        }
        Ok((
            Self::new(particles, restored.take("time")?, step)?,
            restored.take("stream")?,
        ))
    }
}

use serde::{Deserialize, Serialize};
use std::collections::BTreeSet;
use wishbone::spatial::PairMode;

#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct EdgeRecord {
    id: u64,
    pairing: Option<u64>,
    endpoints: [usize; 2],
    directed: bool,
    continuous: bool,
    spring: bool,
    window: bool,
}
#[derive(Serialize, Deserialize)]
#[serde(deny_unknown_fields)]
struct Topology {
    size: usize,
    rank: usize,
    edges: Vec<EdgeRecord>,
    retired: Vec<u64>,
}

impl<const N: usize> Network<N> {
    /// Preserve ordered bonds, retired lifetimes, image offsets, laws and windows.
    /// Save the associated motion and experiment separately at the same boundary.
    pub fn checkpoint(&self) -> Result<Snapshot> {
        let mut retired = self.used.clone();
        let mut edges = Vec::new();
        let mut parameters = Vec::new();
        let mut images = Vec::new();
        for b in &self.bonds {
            retired.remove(&b.id);
            let (first, second) = match b.law {
                RadialLaw::Spring(k, r) => (k.value(), r),
                RadialLaw::Power(k, a) => (k, a),
            };
            let (lo, hi) = b
                .window
                .map(|w| (w.lower, w.upper))
                .unwrap_or((zero(), zero()));
            parameters.extend([first, second, lo, hi]);
            images.extend(match b.image {
                ImageRule::Nearest => [zero(); N],
                ImageRule::Continuous(x) => x,
            });
            edges.push(EdgeRecord {
                id: b.id,
                pairing: b.pairing_key,
                endpoints: b.endpoints,
                directed: b.mode == PairMode::Directed,
                continuous: matches!(b.image, ImageRule::Continuous(_)),
                spring: matches!(b.law, RadialLaw::Spring(..)),
                window: b.window.is_some(),
            });
        }
        let topology = Topology {
            edges,
            size: self.size,
            rank: N,
            retired: retired.into_iter().collect(),
        };
        let schema =
            serde_json::to_string(&topology).map_err(|_| invalid("invalid network metadata"))?;
        let axis = Axis::new(self.bonds.len(), None, Some("bond"))?;
        let matrix = |n| Axis::new(n, None, None);
        let p = Matrix::<Real, F64>::new(
            axis.clone(),
            matrix(4)?,
            Values(parameters),
            Property::GENERAL,
        )?;
        let w = Matrix::<Real, I64>::new(axis, matrix(N)?, Values(images), Property::GENERAL)?;
        Dataset::new(
            [("parameters", &p), ("images", &w)],
            Metadata::from([("network-0.0.1".into(), schema)]),
        )?
        .serialize(Purpose::CHECKPOINT)
    }
    /// Verify a checkpoint, revalidate the network and restore its lifetime history.
    pub fn restore(snapshot: &Snapshot) -> Result<Self> {
        let mut data = snapshot.deserialize(Roots::ALL, Restore::WORKING)?;
        let header = snapshot.describe();
        require(
            header.purpose == Purpose::CHECKPOINT,
            "expected network checkpoint",
        )?;
        let schema = header
            .metadata
            .get("network-0.0.1")
            .ok_or_else(|| invalid("network schema"))?;
        let t: Topology =
            serde_json::from_str(schema).map_err(|_| invalid("invalid network topology"))?;
        let p = data.take::<Matrix<Real, F64>>("parameters")?;
        let w = data.take::<Matrix<Real, I64>>("images")?;
        require(
            t.rank == N
                && p.describe().tensor.shape == [t.edges.len(), 4]
                && w.describe().tensor.shape == [t.edges.len(), N],
            "network dimensions",
        )?;
        let mut bonds = Vec::with_capacity(t.edges.len());
        for (idx, b) in t.edges.into_iter().enumerate() {
            let read = |k| p.read_component(Canonical([idx + 1, k]));
            let law = if b.spring {
                RadialLaw::Spring(Stiffness::new(read(1)?)?, read(2)?)
            } else {
                RadialLaw::Power(read(1)?, read(2)?)
            };
            let window = if b.window {
                Some(Window::new(read(3)?, read(4)?)?)
            } else {
                None
            };
            let image = if b.continuous {
                let mut x = [zero(); N];
                for (k, v) in x.iter_mut().enumerate() {
                    *v = w.read_component(Canonical([idx + 1, k + 1]))?;
                }
                ImageRule::Continuous(x)
            } else {
                ImageRule::Nearest
            };
            bonds.push(Bond {
                id: b.id,
                pairing_key: b.pairing,
                endpoints: b.endpoints,
                law,
                window,
                image,
                mode: if b.directed {
                    PairMode::Directed
                } else {
                    PairMode::Unordered
                },
            });
        }
        let mut network = Self::new(t.size, bonds)?;
        let retired: BTreeSet<_> = t.retired.iter().copied().collect();
        require(
            retired.len() == t.retired.len() && retired.is_disjoint(&network.used),
            "invalid retired lifetimes",
        )?;
        network.used.extend(retired);
        Ok(network)
    }
}
