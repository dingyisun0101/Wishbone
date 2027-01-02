//! Version 1 of the indexed word mapping. All fields are encoded independently
//! of machine endianness, worker count, physical storage and process-local IDs.
use super::*;
use sha2::{Digest, Sha256};

fn integer(h: &mut Sha256, v: u64) {
    h.update(v.to_le_bytes());
}
fn string(h: &mut Sha256, s: &str) {
    integer(h, s.len() as u64);
    h.update(s.as_bytes());
}
fn key(h: &mut Sha256, k: &crate::Key) {
    match k {
        crate::Key::Integer(v) => {
            h.update([1]);
            h.update(v.to_le_bytes());
        }
        crate::Key::Label(s) => {
            h.update([2]);
            string(h, s);
        }
        crate::Key::Tuple(parts) => {
            h.update([3]);
            integer(h, parts.len() as u64);
            for part in parts {
                key(h, part);
            }
        }
    }
}
pub(super) struct Prefix {
    pub(super) key: [u32; 2],
    address: Sha256,
}
impl Prefix {
    pub(super) fn new(seed: u64, path: &[String], draw: u64, rank: usize) -> Self {
        let start = |tag: &[u8]| {
            let mut h = Sha256::new();
            h.update(tag);
            integer(&mut h, seed);
            integer(&mut h, path.len() as u64);
            for s in path {
                string(&mut h, s);
            }
            h
        };
        let bytes = start(b"wishbone.random.key.1").finalize();
        let k = u64::from_le_bytes(bytes[..8].try_into().unwrap()) ^ draw;
        let mut address = start(b"wishbone.random.address.1");
        integer(&mut address, rank as u64);
        Self {
            key: [k as u32, (k >> 32) as u32],
            address,
        }
    }
    pub(super) fn counter<const N: usize>(
        &self,
        axes: &[Axis; N],
        pos: [usize; N],
        origin: &[usize; N],
    ) -> [u32; 3] {
        let address = self.address(axes, &pos, origin);
        std::array::from_fn(|i| u32::from_le_bytes(address[i * 4..i * 4 + 4].try_into().unwrap()))
    }
    pub(super) fn address(&self, axes: &[Axis], pos: &[usize], origin: &[usize]) -> [u8; 32] {
        let mut h = self.address.clone();
        for (i, a) in axes.iter().enumerate() {
            let crate::types::AxisInfo {
                indices: labels,
                role,
                ..
            } = a.describe();
            integer(&mut h, (i + 1) as u64);
            string(&mut h, role.unwrap_or_default());
            if let Some(members) = labels {
                key(&mut h, members[pos[i] - 1].describe().key);
            } else {
                h.update([0]);
                integer(&mut h, (origin[i] + (pos[i] - 1)) as u64);
            }
        }
        integer(&mut h, 0); // empty internal path for a univariate law
        h.finalize().into()
    }
    pub(super) fn words(&self, counter: [u32; 3]) -> Words {
        Words {
            key: self.key,
            counter,
            block: [0; 4],
            next: 0,
            split: None,
            offset: 0,
        }
    }
}

fn philox(mut c: [u32; 4], mut k: [u32; 2]) -> [u32; 4] {
    for _ in 0..10 {
        let a = u64::from(c[0]) * 0xd2511f53;
        let b = u64::from(c[2]) * 0xcd9e8d57;
        c = [
            (b >> 32) as u32 ^ c[1] ^ k[0],
            b as u32,
            (a >> 32) as u32 ^ c[3] ^ k[1],
            a as u32,
        ];
        k[0] = k[0].wrapping_add(0x9e3779b9);
        k[1] = k[1].wrapping_add(0xbb67ae85);
    }
    c
}
pub(super) struct Words {
    key: [u32; 2],
    counter: [u32; 3],
    block: [u32; 4],
    next: u64,
    split: Option<(u64, u64)>,
    pub(super) offset: usize,
}
impl Words {
    pub(super) fn word(&mut self) -> Result<u32> {
        if let Some((state, start)) = self.split {
            let k = start
                .checked_add(self.next / 2)
                .ok_or_else(|| invalid("exhausted SplitMix64 address"))?;
            let raw = mix(state, k);
            let part = (raw >> (32 * (self.next % 2))) as u32;
            self.next = self
                .next
                .checked_add(1)
                .ok_or_else(|| invalid("exhausted SplitMix64 sequence"))?;
            return Ok(part);
        }
        let lane = (self.next % 4) as usize;
        if lane == 0 {
            let [a, b, c] = self.counter;
            let d = u32::try_from(self.next / 4).map_err(|_| invalid("word sequence exhausted"))?;
            self.block = philox([a, b, c, d], self.key);
        }
        self.next += 1;
        Ok(self.block[lane])
    }
    pub(super) fn bits(&mut self, n: u32) -> Result<u128> {
        let mut x = 0u128;
        for shift in (0..n).step_by(32) {
            x |= u128::from(self.word()?) << shift;
        }
        Ok(if n == 128 { x } else { x & ((1u128 << n) - 1) })
    }
    // Rejection against an inclusive upper bound handles the entire u128
    // interval without ever constructing 2^128 in the component dtype.
    pub(super) fn bounded(&mut self, maximum: u128) -> Result<u128> {
        if self.split.is_some() && maximum < u128::from(u64::MAX) {
            let b = maximum as u64 + 1;
            loop {
                let product = self.bits(64)? * u128::from(b);
                if product as u64 >= b.wrapping_neg() % b {
                    return Ok(product >> 64);
                }
            }
        }
        let width = 128 - maximum.leading_zeros();
        loop {
            let candidate = self.bits(width)?;
            if candidate <= maximum {
                return Ok(candidate);
            }
        }
    }
}

fn mix(state: u64, coordinate: u64) -> u64 {
    splitmix(state ^ splitmix(coordinate.wrapping_add(0x9e3779b97f4a7c15)))
}
fn splitmix(mut z: u64) -> u64 {
    z = z.wrapping_add(0x9e3779b97f4a7c15);
    z = (z ^ (z >> 30)).wrapping_mul(0xbf58476d1ce4e5b9);
    z = (z ^ (z >> 27)).wrapping_mul(0x94d049bb133111eb);
    z ^ (z >> 31)
}
/// First three coordinates shared by raw word access and typed distributions.
pub(super) struct SplitPrefix(u64);
impl SplitPrefix {
    #[inline]
    pub(super) fn new(seed: u64, step: u64, domain: u64) -> Self {
        Self(mix(mix(splitmix(seed ^ 0x6a09e667f3bcc909), step), domain))
    }
    #[inline]
    fn state(&self, item: u64, component: u64) -> u64 {
        mix(mix(self.0, item), component)
    }
    #[inline]
    pub(super) fn word(&self, Component(item, component, word): Component) -> u64 {
        mix(self.state(item, component), word)
    }
}
impl Words {
    pub(super) fn split(
        &mut self,
        seed: u64,
        step: u64,
        domain: u64,
        Component(item, component, word): Component,
    ) {
        let prefix = SplitPrefix::new(seed, step, domain);
        self.split = Some((prefix.state(item, component), word));
    }
    pub(super) fn fork(&self, domain: u64) -> Self {
        let mut state = Self {
            key: self.key,
            counter: self.counter,
            block: [0; 4],
            next: 0,
            split: None,
            offset: self.offset,
        };
        if let Some((seed, _)) = self.split {
            state.split = Some((mix(seed, domain), 0));
        } else {
            let mut h = Sha256::new();
            h.update(b"wishbone.random.child.1");
            for c in self.counter {
                h.update(c.to_le_bytes())
            }
            integer(&mut h, domain);
            let digest = h.finalize();
            state.counter = std::array::from_fn(|i| {
                u32::from_le_bytes(digest[i * 4..i * 4 + 4].try_into().unwrap())
            });
        }
        state
    }
    pub(super) fn is_split(&self) -> bool {
        self.split.is_some()
    }
}
#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn published_vectors_and_stable_addresses() -> Result<()> {
        assert_eq!(
            philox([0; 4], [0; 2]),
            [0x6627e8d5, 0xe169c58d, 0xbc57ac4c, 0x9b00dbd8]
        );
        let p = Prefix::new(0, &[], 0, 0);
        assert_eq!(p.key, [0xbbfaf300, 0x084b44e5]);
        assert_eq!(
            p.counter(&[], [], &[]),
            [0xd641f429, 0x5aa07a13, 0x68b3f884]
        );
        let id = crate::ObjectId::fresh();
        let set = crate::IndexSet::with_id(id, ["A"])?;
        let a = Axis::build(1, Some((id, set.members().to_vec())), Some("i".into()))?;
        let p = Prefix::new(731, &["example.normal".to_owned()], 5, 1);
        assert_eq!(p.key, [0xa48a40e3, 0x22896974]);
        let counter = p.counter(&[a], [1], &[1]);
        assert_eq!(counter, [0xf234a998, 0xffcbd70a, 0x749780a2]);
        let mut words = p.words(counter);
        for _ in 0..7 {
            words.word()?;
        }
        assert_eq!(
            words.word()?,
            philox([counter[0], counter[1], counter[2], 1], p.key)[3]
        );
        words.next = (u64::from(u32::MAX) + 1) * 4;
        assert!(words.word().is_err());
        Ok(())
    }
}
