//! Per-entity lists of incidence positions. The indices belong to the
//! graph, independent of numerical attributes and serialized records.
use super::*;

/// Position zero terminates a chain. Other values are one-based record
/// positions, so the index needs one word per entity and per occurrence.
#[derive(Debug)]
pub(super) struct Links {
    slots: Vec<usize>,
    heads: usize,
}

impl Links {
    fn new(entities: usize, count: usize) -> Option<Self> {
        // A scan needs no extra metadata. Prefer it for tiny inputs and
        // avoid a dense vertex table for mostly isolated vertices.
        if count < 64 || entities > count.saturating_mul(4) {
            return None;
        }
        let len = entities.checked_add(count)?;
        let mut slots = buffer(len).ok()?;
        slots.resize(len, 0);
        Some(Self {
            slots,
            heads: entities,
        })
    }

    fn insert(&mut self, entity: usize, occurrence: usize) {
        self.slots[self.heads + occurrence] = self.slots[entity];
        self.slots[entity] = occurrence + 1;
    }

    pub(super) fn find<'a>(
        &self,
        entity: usize,
        records: &'a [Incidence],
        filter: RoleFilter,
    ) -> Vec<&'a Incidence> {
        let mut found = Vec::new();
        let mut next = self.slots[entity];
        while next != 0 {
            let entry = &records[next - 1];
            if filter.0.is_none_or(|r| r == entry.role) {
                found.push(entry);
            }
            next = self.slots[self.heads + next - 1];
        }
        // Validation visited records in canonical order and prepended
        // each occurrence, including each distinct endpoint of a loop.
        found.reverse();
        found
    }
}

#[derive(Debug)]
pub(super) struct Lookup {
    pub(super) vertices: Option<Links>,
    pub(super) edges: Option<Links>,
}
impl Lookup {
    pub(super) fn build<D: Direction, A: Arity>(records: &mut GraphRecords) -> Result<Self> {
        let n = records.incidences.len();
        let mut vertices = Links::new(records.vertices.members().len(), n);
        let mut edges = Links::new(records.edges.members().len(), n);
        records.validate_with::<D, A>(|i, v, e| {
            if let Some(links) = &mut vertices {
                links.insert(v, i);
            }
            if let Some(links) = &mut edges {
                links.insert(e, i);
            }
        })?;
        Ok(Self { vertices, edges })
    }
}
