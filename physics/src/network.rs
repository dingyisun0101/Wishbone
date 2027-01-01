use super::*;
use wishbone::runtime::Execution;
/// Distance convention at a physical interaction threshold.
#[derive(Clone, Copy, Debug)]
pub enum Separation {
    /// Ordered Cartesian norm, without forming the unscaled sum of squares.
    Cartesian,
    /// Sum squared components in coordinate order, omit a nonfinite sum
    /// or a sum at most this value, then take its square root.
    SquaredExclusion(Quantity<F64>),
}

use std::collections::BTreeSet;
use wishbone::{
    random::{Bernoulli, Draw, Random, RandomStream},
    spatial::{Candidate, DegreeLimits, Image, MatchingRule, PairMode, degree_matching},
};

/// How an interaction follows a periodic image.
#[derive(Debug, Clone, Copy, PartialEq)]
pub enum ImageRule<const N: usize> {
    /// Recompute shortest displacement at each force evaluation.
    Nearest,
    /// Keep a particular relative winding.
    Continuous(Image<N>),
}
/// A persistent interaction. Identity belongs to the lifetime, independent of its endpoints.
#[derive(Debug, Clone, Copy, PartialEq)]
pub struct Bond<const N: usize> {
    /// Unique lifetime identifier.
    pub id: u64,
    /// Corresponding event identity in a paired experiment.
    pub pairing_key: Option<u64>,
    /// Ordered, one-based particle positions.
    pub endpoints: [usize; 2],
    /// Orientation for degree constraints. Central forces are always balanced.
    pub mode: PairMode,
    /// Periodic image policy.
    pub image: ImageRule<N>,
    /// Interaction model.
    pub law: RadialLaw<F64>,
    /// Optional inclusive distance bounds.
    pub window: Option<Window<F64>>,
}
/// Proposed new interaction and rank.
#[derive(Debug, Clone, Copy)]
pub struct Formation<const N: usize> {
    /// Requested lifetime.
    pub bond: Bond<N>,
    /// Larger priorities are considered first. Equal ranks use the event key.
    pub priority: i64,
}
/// Accepted events in deterministic order.
#[derive(Clone, Debug)]
pub struct Changes<const N: usize> {
    /// Retired lifetimes in increasing identity order, with their pre-event images.
    pub broken: Vec<Bond<N>>,
    /// Accepted candidates in priority order.
    pub formed: Vec<Bond<N>>,
}
impl<const N: usize> Changes<N> {
    /// Apply both endpoint impulses for each accepted event. The callback observes
    /// the original motion throughout, first for retirements and then for births.
    pub fn impulses(
        &self,
        motion: &Motion<F64, N>,
        mut impulse: impl FnMut(&Bond<N>, bool) -> Result<[Point<F64, N>; 2]>,
    ) -> Result<Motion<F64, N>> {
        let mut events = Vec::new();
        for (b, forming) in self
            .broken
            .iter()
            .map(|b| (b, false))
            .chain(self.formed.iter().map(|b| (b, true)))
        {
            let values = impulse(b, forming)?;
            for (particle, momentum) in b.endpoints.into_iter().zip(values) {
                events.push(Impulse { particle, momentum })
            }
        }
        motion.impulses(&events)
    }
}
/// Persistent spring and power-law network with explicit binary64 winding tracking.
#[derive(Debug, Clone, PartialEq)]
pub struct Network<const N: usize> {
    pub(crate) size: usize,
    pub(crate) bonds: Vec<Bond<N>>,
    pub(crate) used: BTreeSet<u64>,
}
impl<const N: usize> State for Network<N> {
    fn validate_successor(&self, next: &Self) -> Result<()> {
        require(
            next.size == self.size && self.used.is_subset(&next.used),
            "changed network population or lost lifetime history",
        )?;
        for b in &next.bonds {
            if self.used.contains(&b.id) {
                let old = self
                    .bonds
                    .binary_search_by_key(&b.id, |b| b.id)
                    .map_err(|_| invalid("retired lifetime"))?;
                let prev = &self.bonds[old];
                require(
                    prev.endpoints == b.endpoints
                        && prev.mode == b.mode
                        && prev.pairing_key == b.pairing_key,
                    "changed bond identity",
                )?;
            }
        }
        Ok(())
    }
}
fn key<const N: usize>(b: &Bond<N>) -> u64 {
    b.pairing_key.unwrap_or(b.id)
}
fn validate<const N: usize>(b: &Bond<N>, size: usize) -> Result<()> {
    endpoints(b.endpoints, size)?;
    b.law.validate()
}
impl<const N: usize> Network<N> {
    /// Validate endpoints, parameters and unique lifetime and event keys.
    pub fn new(size: usize, mut bonds: Vec<Bond<N>>) -> Result<Self> {
        require(N > 0 && size > 0, "empty network")?;
        let mut used = BTreeSet::new();
        let mut keys = BTreeSet::new();
        for b in &bonds {
            validate(b, size)?;
            require(
                used.insert(b.id) && keys.insert(key(b)),
                "duplicate bond identifier or pairing key",
            )?;
        }
        bonds.sort_unstable_by_key(|b| b.id);
        Ok(Self { size, bonds, used })
    }
    /// Active lifetimes in deterministic accumulation order.
    pub fn bonds(&self) -> &[Bond<N>] {
        &self.bonds
    }
    /// Draw one Bernoulli trial at a stable event key. Birth and retirement use distinct branches.
    pub fn trial(
        stream: &RandomStream,
        step: u64,
        bond: &Bond<N>,
        forming: bool,
        probability: Quantity<F64>,
    ) -> Result<bool> {
        let branch = stream
            .branch(if forming { "formation" } else { "breakage" })?
            .branch(&key(bond).to_string())?;
        let event = Quantity::<U32>::new(Random(&branch, Draw::at(step), Bernoulli(probability)))?;
        Ok(event == one())
    }
    /// Retire lifetimes before applying simultaneous degree limits. Failed
    /// attempts are omitted by the caller. All candidates are validated before selection.
    pub fn resolve(
        &self,
        retire: &[u64],
        formations: &[Formation<N>],
        limits: &[DegreeLimits],
        rule: MatchingRule,
    ) -> Result<(Self, Changes<N>)> {
        require(limits.len() == self.size, "degree limit count")?;
        let mut capacity = limits.to_vec();
        let mut retiring: BTreeSet<_> = retire.iter().copied().collect();
        require(retiring.len() == retire.len(), "duplicate breakage")?;
        let mut next = self.clone();
        next.bonds.clear();
        let mut changes = Changes {
            broken: vec![],
            formed: vec![],
        };
        let mut keys = BTreeSet::new();
        let decrease = |value: &mut u64| -> Result<()> {
            *value = value
                .checked_sub(1)
                .ok_or_else(|| invalid("remaining bonds exceed capacity"))?;
            Ok(())
        };
        for &bond in &self.bonds {
            if retiring.remove(&bond.id) {
                changes.broken.push(bond);
                continue;
            }
            let (i, j) = endpoints(bond.endpoints, self.size)?;
            decrease(&mut capacity[i].incident)?;
            decrease(&mut capacity[j].incident)?;
            if bond.mode == PairMode::Directed {
                decrease(&mut capacity[i].outgoing)?;
                decrease(&mut capacity[j].incoming)?;
            }
            keys.insert(key(&bond));
            next.bonds.push(bond);
        }
        require(retiring.is_empty(), "unknown breakage")?;
        let mut ids = BTreeSet::new();
        for f in formations {
            validate(&f.bond, self.size)?;
            require(
                !self.used.contains(&f.bond.id)
                    && ids.insert(f.bond.id)
                    && keys.insert(key(&f.bond)),
                "duplicate lifetime or formation key",
            )?;
        }
        let mut ranked = formations.to_vec();
        ranked.sort_unstable_by_key(|f| (std::cmp::Reverse(f.priority), key(&f.bond)));
        let pairs: Vec<_> = ranked
            .iter()
            .map(|f| Candidate {
                mode: f.bond.mode,
                endpoints: f.bond.endpoints,
            })
            .collect();
        let accepted = degree_matching(&capacity, &pairs, rule)?;
        for (candidate, yes) in ranked.into_iter().zip(accepted) {
            if yes {
                next.bonds.push(candidate.bond);
                next.used.insert(candidate.bond.id);
                changes.formed.push(candidate.bond)
            }
        }
        next.bonds.sort_unstable_by_key(|b| b.id);
        Ok((next, changes))
    }
    /// Update all continuous images after wrapping the particle coordinates.
    pub fn after_crossings(
        &self,
        space: &Cartesian<F64, N>,
        crossings: &[Image<N>],
    ) -> Result<Self> {
        require(crossings.len() == self.size, "crossing count")?;
        let mut next = self.clone();
        for b in &mut next.bonds {
            if let ImageRule::Continuous(image) = b.image {
                let (i, j) = endpoints(b.endpoints, self.size)?;
                b.image = ImageRule::Continuous(space.image_after_crossings(
                    image,
                    crossings[i],
                    crossings[j],
                )?);
            }
        }
        Ok(next)
    }
    /// Return accelerations and potential in lifetime order. The placement
    /// controls the batch of nearest-image distances and displacements.
    /// Continuous windings, force laws and ordered accumulation execute on CPU.
    pub fn totals(
        &self,
        motion: &Motion<F64, N>,
        space: &Cartesian<F64, N>,
        rule: Separation,
        placement: Execution,
    ) -> Result<(Vec<Point<F64, N>>, Quantity<F64>)> {
        require(motion.particles.len() == self.size, "invalid network size")?;
        if let Separation::SquaredExclusion(t) = rule {
            require(nonnegative(t)?, "invalid squared threshold")?;
        }
        let pairs: Vec<_> = self
            .bonds
            .iter()
            .filter(|b| {
                matches!(b.image, ImageRule::Nearest)
                    && b.endpoints
                        .iter()
                        .all(|&i| motion.particles[i - 1].status != Status::Inactive)
            })
            .map(|b| b.endpoints)
            .collect();
        let points: Vec<_> = motion.particles.iter().map(|p| p.position).collect();
        let mut images = space.pair_geometry(&points, &pairs, placement)?.into_iter();
        let mut out = vec![[zero(); N]; self.size];
        let mut energy = zero();
        for b in &self.bonds {
            let (i, j) = endpoints(b.endpoints, self.size)?;
            let (p, q) = (motion.particles[i], motion.particles[j]);
            if p.status == Status::Inactive || q.status == Status::Inactive {
                continue;
            }
            let (delta, distance) = match b.image {
                ImageRule::Nearest => {
                    let hit = images
                        .next()
                        .ok_or_else(|| invalid("missing geometric pair"))?;
                    (hit.displacement, hit.distance)
                }
                ImageRule::Continuous(image) => {
                    let delta = space.displacement_in_image(p.position, q.position, image)?;
                    let distance = Cartesian::new(None)?.distance([zero(); N], delta)?;
                    (delta, distance)
                }
            };
            let r = match rule {
                Separation::Cartesian => distance,
                Separation::SquaredExclusion(bound) => {
                    let mut sum = zero();
                    for v in delta {
                        let square = (&v).result_in(NEW_OBJ).scalar_multiplication(&v)?.finish();
                        sum = (&sum).result_in(NEW_OBJ).scalar_addition(&square)?.finish();
                    }
                    if !sum.is_finite() || sum.numeric_order(&bound)?.is_le() {
                        continue;
                    }
                    sqrt(sum)?
                }
            };
            if r == zero() {
                continue;
            }
            if let Some(w) = b.window
                && !w.contains(r)?
            {
                continue;
            }
            let value = b.law.evaluate(r)?;
            radial::accumulate(motion, &mut out, (i, j), delta, r, value.outward)?;
            energy = add(energy, value.potential)?;
        }
        Ok((out, energy))
    }
}
