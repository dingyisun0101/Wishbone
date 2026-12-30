//! Scratch placement is calculated entirely in host byte offsets. A hit
//! borrows an immutable interval. Every other write needs a disjoint gap.
use super::{Failure, Result, align};
use crate::InputId;
use std::sync::{Arc, Weak};

pub(super) const KEEP: usize = 6;
const SLOTS: usize = 5; // left, right, row indices, output, status or library scratch
#[derive(Clone)]
pub(super) enum Key {
    Data(Weak<()>, [usize; 4]),
    Rows(Weak<[usize]>),
}
impl Key {
    pub(super) fn data(id: &InputId) -> Self {
        Self::Data(Arc::downgrade(&id.generation), id.region)
    }
    fn live(&self) -> bool {
        match self {
            Self::Data(id, _) => id.strong_count() > 0,
            Self::Rows(id) => id.strong_count() > 0,
        }
    }
}
impl PartialEq for Key {
    fn eq(&self, rhs: &Self) -> bool {
        match (self, rhs) {
            (Self::Data(a, x), Self::Data(b, y)) => a.ptr_eq(b) && x == y,
            (Self::Rows(a), Self::Rows(b)) => a.ptr_eq(b),
            _ => false,
        }
    }
}

#[derive(Copy, Clone, Default, Debug)]
struct Span {
    at: usize,
    len: usize,
}
impl Span {
    fn end(self) -> usize {
        self.at + self.len
    }
    fn overlaps(self, other: Self) -> bool {
        self.len > 0 && other.len > 0 && self.at < other.end() && other.at < self.end()
    }
}
#[derive(Default)]
pub(super) struct Cache([Option<(Key, Span)>; KEEP]);
pub(super) struct Layout {
    spans: [Span; SLOTS],
    pub(super) send: [bool; 3],
    keys: [Option<Key>; 3],
}
impl Layout {
    pub(super) fn offsets(&self) -> [usize; SLOTS] {
        self.spans.map(|s| s.at)
    }
    pub(super) fn upload(&self) -> usize {
        self.send
            .iter()
            .zip(self.spans)
            .map(|(send, b)| if *send { b.len } else { 0 })
            .sum()
    }
}
/// Input intervals are already in bounds. Empty intervals never claim
/// bytes. Start every nonempty region on a 256-byte boundary.
fn gap(taken: &[Span], len: usize, limit: usize) -> Option<Span> {
    let mut block = Span { at: 0, len };
    loop {
        if len > limit.checked_sub(block.at)? {
            return None;
        }
        let Some(hit) = taken.iter().find(|&&s| s.overlaps(block)) else {
            return Some(block);
        };
        block.at = align(hit.end()).ok()?;
    }
}
impl Cache {
    pub(super) fn contains(&self, key: &Key, len: usize) -> bool {
        self.0
            .iter()
            .flatten()
            .any(|(k, s)| k == key && s.len == len)
    }
    /// The previous assignment's device payload is read before publishing
    /// the next generation. If packing took its space, use the host bytes.
    pub(super) fn copy_source(
        &self,
        copy: &crate::Copied,
        bytes: usize,
        layout: &Layout,
    ) -> Option<usize> {
        let key = Key::Data(Arc::downgrade(&copy.generation), [copy.origin, 0, 0, 0]);
        self.0.iter().flatten().find_map(|(k, s)| {
            (k == &key && s.len == bytes && !layout.spans.iter().any(|b| b.overlaps(*s)))
                .then_some(s.at)
        })
    }
    pub(super) fn plan(
        &self,
        keys: [Option<Key>; 3],
        sizes: [usize; SLOTS],
        limit: usize,
    ) -> Result<Layout> {
        // Prefer to retain other live generations. If that fragments the
        // workspace, keep only the requested hits, then try compact order.
        for pass in 0..3 {
            let mut spans = [Span::default(); SLOTS];
            let mut used = [false; KEEP];
            let mut taken = [Span::default(); KEEP + SLOTS];
            let mut send = [false; 3];
            for i in 0..3 {
                if sizes[i] == 0 {
                    continue;
                }
                if pass < 2
                    && let Some(key) = &keys[i]
                    && let Some((j, block)) = self.0.iter().enumerate().find_map(|(j, item)| {
                        let (other, span) = item.as_ref()?;
                        (!used[j] && key == other && sizes[i] == span.len && span.end() <= limit)
                            .then_some((j, *span))
                    })
                {
                    used[j] = true;
                    taken[j] = block;
                    spans[i] = block;
                } else {
                    send[i] = true;
                }
            }
            if pass == 0 {
                for (j, item) in self.0.iter().enumerate() {
                    if let Some((key, span)) = item
                        && key.live()
                    {
                        taken[j] = *span;
                    }
                }
            }
            let mut fit = true;
            let mut order = [0, 1, 2, 3, 4];
            if pass == 1 {
                // Preserve current hits by fitting the largest remaining
                // interval first. A scalar in the only result-sized gap
                // would force a second upload of the preceding output.
                order.sort_unstable_by_key(|&i| std::cmp::Reverse(sizes[i]));
            }
            for i in order {
                if spans[i].len != 0 || sizes[i] == 0 {
                    continue;
                }
                let Some(block) = gap(&taken, sizes[i], limit) else {
                    fit = false;
                    break;
                };
                spans[i] = block;
                taken[KEEP + i] = block;
            }
            if fit {
                return Ok(Layout { spans, send, keys });
            }
        }
        Err(Failure::Capacity)
    }
    /// Invalidate before any copy. A driver or arithmetic failure can
    /// discard hits but cannot leave partially overwritten data reusable.
    pub(super) fn begin(&mut self, layout: &Layout) {
        for entry in &mut self.0 {
            if let Some((key, span)) = entry
                && (!key.live() || layout.spans.iter().any(|s| s.overlaps(*span)))
            {
                *entry = None;
            }
        }
    }
    pub(super) fn publish(&mut self, layout: Layout, output: Option<&InputId>) {
        for (key, span) in layout
            .keys
            .into_iter()
            .chain([output.map(Key::data)])
            .zip(layout.spans)
        {
            if let Some(key) = key
                && span.len > 0
            {
                let p = self.0.iter().position(Option::is_none).unwrap_or(KEEP - 1);
                self.0[..=p].rotate_right(1);
                self.0[0] = Some((key, span));
            }
        }
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    fn id() -> InputId {
        InputId {
            generation: Arc::new(()),
            region: [0; 4],
        }
    }
    #[test]
    fn hits_survive_swaps_and_gaps_and_private_outputs_never_alias() {
        let ids = [id(), id(), id(), id(), id(), id(), id(), id()];
        let mut cache = Cache::default();
        let mut bytes = vec![0usize; 4096];
        for step in 0..4096 {
            let a = step % 8;
            let b = (9 - step % 8) % 8;
            let z = (a + 3) % 8;
            let size = |i| 1 + ((i + 1) * 53) % 550;
            let keys = [Some(Key::data(&ids[a])), Some(Key::data(&ids[b])), None];
            let sizes = [size(a), size(b), 0, size(z), 8];
            let minimum = sizes[..4].iter().map(|&s| align(s).unwrap()).sum::<usize>() + 8;
            let cap = if step % 7 == 0 { minimum } else { bytes.len() };
            let layout = cache.plan(keys, sizes, cap).unwrap();
            cache.begin(&layout);
            for (i, block) in layout.spans.iter().enumerate() {
                assert_eq!(block.at % 256, 0);
                assert!(block.end() <= cap);
                assert_eq!(block.len, sizes[i]);
                assert!(!layout.spans[..i].iter().any(|s| s.overlaps(*block)));
                let data = &mut bytes[block.at..block.end()];
                if i < 2 && !layout.send[i] {
                    assert!(data.iter().all(|&v| v == [a, b][i] + 1));
                } else {
                    data.fill([a, b, 8, z, 9][i] + 1);
                }
            }
            cache.publish(layout, Some(&ids[z]));
        }
    }
    #[test]
    fn a_scalar_does_not_displace_a_resident_window_result() {
        let mut cache = Cache::default();
        let (original, result) = (id(), id());
        let cap = 512 + 512 + 256 + 8;
        let first = cache
            .plan(
                [Some(Key::data(&original)), None, None],
                [280, 0, 0, 264, 8],
                cap,
            )
            .unwrap();
        assert_eq!(first.upload(), 280);
        cache.begin(&first);
        cache.publish(first, Some(&result));
        let scaled = cache
            .plan(
                [Some(Key::data(&result)), None, None],
                [264, 8, 0, 264, 8],
                cap,
            )
            .unwrap();
        assert_eq!(scaled.upload(), 8);
        assert_eq!(scaled.offsets(), [512, 1024, 0, 0, 1280]);
    }
    #[test]
    fn swapped_operands_and_previous_results_need_no_copy() {
        let mut cache = Cache::default();
        let (x, y, z) = (id(), id(), id());
        let sizes = [97, 97, 0, 97, 8];
        let keys = |a, b| [Some(Key::data(a)), Some(Key::data(b)), None];
        let first = cache.plan(keys(&x, &y), sizes, 776).unwrap();
        assert_eq!(first.upload(), 194);
        cache.begin(&first);
        cache.publish(first, Some(&z));
        let next = cache.plan(keys(&z, &x), sizes, 776).unwrap();
        assert_eq!(next.upload(), 0);
        assert_eq!(&next.offsets()[..2], &[512, 0]);
        cache.begin(&next);
        assert!(!cache.contains(&Key::data(&z), 97));
        assert!(cache.plan(keys(&x, &y), sizes, 775).is_err());
    }
}
