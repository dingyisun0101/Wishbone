//! Canonical little-endian component order. Runs compare complete scalar bits.
use super::*;

/// Additional byte encoding. Structural storage remains independent.
#[derive(Clone, Copy, Debug, Default, PartialEq, Eq)]
pub enum Compression {
    /// Compress suitable archive regions. Keep checkpoint payloads directly usable.
    #[default]
    AUTOMATIC,
    /// Preserve plain region bytes.
    UNCOMPRESSED,
}
pub(super) fn append<D: Domain, T: DType>(out: &mut Vec<u8>, value: &Scalar<D, T>) {
    for bits in value.bits() {
        out.extend_from_slice(&bits.to_le_bytes()[..size_of::<T::Word>()])
    }
}

// Each packet starts with count minus one in the low seven bits.
// The high bit distinguishes one repeated scalar from a literal sequence.
fn packets(data: &[u8], width: usize, mut emit: impl FnMut(u8, &[u8])) {
    let n = data.len() / width;
    let same =
        |i: usize| data[i * width..(i + 1) * width] == data[(i + 1) * width..(i + 2) * width];
    let mut i = 0;
    while i < n {
        let start = i;
        let limit = n.min(i + 128);
        i += 1;
        if i < n && same(start) {
            while i < limit && same(i - 1) {
                i += 1
            }
            emit(
                128 | (i - start - 1) as u8,
                &data[start * width..(start + 1) * width],
            );
        } else {
            while i < limit && (i + 1 == n || !same(i)) {
                i += 1
            }
            emit((i - start - 1) as u8, &data[start * width..i * width]);
        }
    }
}
pub(super) fn pack(
    spec: &mut Spec,
    region: ImmutableRegion,
    options: &Encoding<'_>,
) -> Result<ImmutableRegion> {
    let data = region.bytes();
    if options.compression == Compression::UNCOMPRESSED
        || options.purpose == Purpose::CHECKPOINT
        || spec.layout != Layout::Dense
        || spec.components == 0
        || data.len() < 4096
    {
        return Ok(region);
    }
    let width = spec.components * (spec.width as usize / 8);
    // A constant-time estimate keeps high-entropy arrays on the direct path.
    let repeats = (0..64)
        .filter(|&j| {
            let i = ((spec.entries - 1) / 64) * j;
            data[i * width..(i + 1) * width] == data[(i + 1) * width..(i + 2) * width]
        })
        .count();
    if repeats < 12 {
        return Ok(region);
    }
    let mut bytes = 0usize;
    packets(data, width, |_, chunk| {
        bytes = bytes.saturating_add(1 + chunk.len())
    });
    if bytes > data.len() - data.len() / 8 || bytes > Runtime::current()?.budget.available() {
        return Ok(region);
    }
    let mut encoded = Allocation::filled(bytes, 0u8)?;
    let mut pos = 0;
    packets(data, width, |header, chunk| {
        encoded[pos] = header;
        pos += 1;
        encoded[pos..pos + chunk.len()].copy_from_slice(chunk);
        pos += chunk.len();
    });
    spec.runs = true;
    spec.bytes = bytes;
    Ok(ImmutableRegion(Arc::new(encoded)))
}
fn walk(
    data: &[u8],
    width: usize,
    expected: usize,
    mut visit: impl FnMut(&[u8], usize),
) -> Result<()> {
    let mut rest = data;
    let mut remaining = expected;
    while let Some((&header, tail)) = rest.split_first() {
        let count = usize::from(header & 127) + 1;
        remaining = remaining
            .checked_sub(count)
            .ok_or_else(|| format_error("excess encoded entries"))?;
        let repeated = header & 128 != 0;
        let bytes = if repeated { width } else { width * count };
        let (packet, next) = tail
            .split_at_checked(bytes)
            .ok_or_else(|| format_error("truncated packet"))?;
        visit(packet, if repeated { count } else { 1 });
        rest = next;
    }
    if remaining != 0 {
        return Err(format_error("missing encoded entries"));
    }
    Ok(())
}
pub(super) fn unpack(spec: &Spec, region: &ImmutableRegion) -> Result<ImmutableRegion> {
    if !spec.runs {
        return Ok(region.clone());
    }
    if spec.layout != Layout::Dense
        || !matches!(spec.components, 1 | 2)
        || !matches!(spec.width, 8 | 16 | 32 | 64 | 128)
    {
        return Err(format_error("invalid compressed type"));
    }
    let width = spec.components * spec.width as usize / 8;
    let n = spec
        .entries
        .checked_mul(width)
        .ok_or_else(|| format_error("compressed size overflow"))?;
    let data = region.bytes();
    if n <= data.len() {
        return Err(format_error("invalid packet length"));
    }
    // First prove the exact expansion length without allocating from unchecked metadata.
    walk(data, width, spec.entries, |_, _| {})?;
    let mut bytes = Allocation::filled(n, 0u8)?;
    let mut p = 0;
    walk(data, width, spec.entries, |chunk, repeats| {
        for _ in 0..repeats {
            bytes[p..p + chunk.len()].copy_from_slice(chunk);
            p += chunk.len();
        }
    })?;
    Ok(ImmutableRegion(Arc::new(bytes)))
}

#[cfg(test)]
mod tests {
    use super::*;
    #[test]
    fn packet_lengths_and_truncation() {
        for width in [1, 2, 4, 8, 16, 32] {
            for n in [0, 1, 2, 126, 127, 128, 129, 255, 256, 257, 1001] {
                let data: Vec<_> = (0..n * width)
                    .map(|i| if i % 997 < 300 { i as u8 } else { 0 })
                    .collect();
                let mut compressed = Vec::new();
                packets(&data, width, |h, c| {
                    compressed.push(h);
                    compressed.extend_from_slice(c)
                });
                let mut plain = Vec::new();
                walk(&compressed, width, n, |c, t| {
                    for _ in 0..t {
                        plain.extend_from_slice(c)
                    }
                })
                .unwrap();
                assert_eq!(data, plain);
                if n > 0 {
                    assert!(walk(&compressed, width, n - 1, |_, _| {}).is_err());
                    compressed.pop();
                    assert!(walk(&compressed, width, n, |_, _| {}).is_err());
                }
            }
        }
    }
}
