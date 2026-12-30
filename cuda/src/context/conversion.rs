//! Explicit component conversion on device, with a single compiled kernel.
use super::*;

#[derive(Clone, Copy)]
pub enum Encoding {
    Unsigned(u32),
    Signed(u32),
    Binary {
        exponent: u32,
        fraction: u32,
        finite_only: bool,
    },
}
impl Encoding {
    fn layout(self) -> Result<(u32, usize)> {
        let (bits, word) = match self {
            Self::Unsigned(n) | Self::Signed(n) if matches!(n, 8 | 16 | 32 | 64 | 128) => {
                (n, n | (u32::from(matches!(self, Self::Signed(_))) << 24))
            }
            Self::Binary {
                exponent: e,
                fraction: f,
                finite_only,
            } if matches!(
                (e, f, finite_only),
                (4, 3, true)
                    | (5, 2, false)
                    | (5, 10, false)
                    | (8, 7, false)
                    | (8, 23, false)
                    | (11, 52, false)
                    | (15, 112, false)
            ) =>
            {
                let n = e + f + 1;
                (
                    n,
                    n | (e << 8) | (f << 16) | (1 << 24) | (u32::from(finite_only) << 25),
                )
            }
            _ => return Err(Failure::Invalid),
        };
        Ok((word, (bits / 8) as usize))
    }
}

/// All offsets are logical elements rather than scalar components.
#[derive(Clone, Copy)]
pub enum Gather<'a> {
    Linear,
    /// Extent and stride pairs, fastest varying axis first.
    Strides(&'a [[u32; 2]]),
    Positions(&'a [u32]),
}

impl<'a> Gather<'a> {
    fn validate(self, len: usize) -> Result<(usize, u32, &'a [u32])> {
        match self {
            Self::Linear => Ok((len, 0, &[])),
            Self::Positions(p) if p.iter().all(|&i| (i as usize) < len) => Ok((p.len(), 0, p)),
            Self::Strides(pairs) if !pairs.is_empty() => {
                let mut count = 1usize;
                let mut last = 0usize;
                for &[n, step] in pairs {
                    if n == 0 {
                        return Err(Failure::Invalid);
                    }
                    count = count.checked_mul(n as usize).ok_or(Failure::Invalid)?;
                    last = (n as usize - 1)
                        .checked_mul(step as usize)
                        .and_then(|x| last.checked_add(x))
                        .ok_or(Failure::Invalid)?;
                }
                if last >= len {
                    return Err(Failure::Invalid);
                }
                Ok((
                    count,
                    u32::try_from(pairs.len()).map_err(|_| Failure::Invalid)?,
                    pairs.as_flattened(),
                ))
            }
            _ => Err(Failure::Invalid),
        }
    }
}

impl Engine {
    pub fn convert(
        &mut self,
        from: Encoding,
        to: Encoding,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<()> {
        self.gather(from, to, input, output, 1, Gather::Linear)
    }

    pub fn gather(
        &mut self,
        from: Encoding,
        to: Encoding,
        input: &[u8],
        output: impl Destination,
        parts: usize,
        route: Gather<'_>,
    ) -> Result<()> {
        self.gather_cached([from, to], input, output, parts, route, None)
            .map(|_| ())
    }

    /// Cache the exact dense source interval. An index map belongs to
    /// this call only. Publish the new output after the conversion check.
    pub fn gather_cached(
        &mut self,
        [from, to]: [Encoding; 2],
        input: &[u8],
        mut output: impl Destination,
        parts: usize,
        route: Gather<'_>,
        id: Option<crate::InputId>,
    ) -> Result<(usize, crate::InputId)> {
        let output_bytes = output.byte_len()?;
        let (src, size) = from.layout()?;
        let (dst, width) = to.layout()?;
        if !matches!(parts, 1 | 2) || !input.len().is_multiple_of(size * parts) {
            return Err(Failure::Invalid);
        }
        let (len, rank, map) = route.validate(input.len() / (size * parts))?;
        let entries = len.checked_mul(parts).ok_or(Failure::Invalid)?;
        let parts = parts as u32;
        if entries == 0
            || entries > i32::MAX as usize
            || entries.checked_mul(width) != Some(output_bytes)
        {
            return Err(Failure::Invalid);
        }
        let count = entries as u32;
        let context = self.context.clone();
        let _bound = context.bind()?;
        let offset = align(input.len())?;
        let table = offset
            .checked_add(align(output_bytes)?)
            .ok_or(Failure::Capacity)?;
        let status = table
            .checked_add(align(size_of_val(map))?)
            .ok_or(Failure::Capacity)?;
        self.reserve(status.checked_add(8).ok_or(Failure::Capacity)?)?;
        let kernel = self.kernel(None)?;
        let layout = self.dense.plan(
            [id.as_ref().map(Key::data), None, None],
            [input.len(), 0, size_of_val(map), output_bytes, 8],
            self.allocated,
        )?;
        let [x, _, indices, z, flag] = layout.offsets().map(|i| self.workspace + i as u64);
        let index = if map.is_empty() { 0 } else { indices };
        let upload = layout.upload();
        let result = crate::InputId::fresh();
        self.dense.begin(&layout);
        self.sparse.operators = [None, None];
        // SAFETY: verified layouts and disjoint ranges above. The arguments
        // match convert.cu, the stream is drained before any borrow expires.
        unsafe {
            let mut pending = Pending(Some(self.stream));
            if layout.send[0] {
                check(dr::cuMemcpyHtoDAsync_v2(
                    x,
                    input.as_ptr().cast(),
                    input.len(),
                    self.stream,
                ))?;
            }
            if !map.is_empty() {
                check(dr::cuMemcpyHtoDAsync_v2(
                    index,
                    map.as_ptr().cast(),
                    size_of_val(map),
                    self.stream,
                ))?;
            }
            check(dr::cuMemsetD8Async(flag, 255, 8, self.stream))?;
            macro_rules! arg {
                ($v:ident) => {
                    std::ptr::from_ref(&$v).cast_mut().cast()
                };
            }
            let mut args = [
                arg!(x),
                arg!(z),
                arg!(flag),
                arg!(count),
                arg!(src),
                arg!(dst),
                arg!(index),
                arg!(rank),
                arg!(parts),
            ];
            check(dr::cuLaunchKernel(
                kernel,
                count.div_ceil(256),
                1,
                1,
                256,
                1,
                1,
                0,
                self.stream,
                args.as_mut_ptr(),
                null_mut(),
            ))?;
            check(dr::cuStreamSynchronize(self.stream))?;
            pending.0 = None;
            let mut first = u64::MAX;
            check(dr::cuMemcpyDtoH_v2(
                std::ptr::from_mut(&mut first).cast(),
                flag,
                8,
            ))?;
            if first != u64::MAX {
                return Err(Failure::Arithmetic {
                    index: first as usize,
                    code: 6,
                });
            }
            // The validated output occupies [z, z + output_bytes).
            output.receive(z)?;
        }
        self.dense.publish(layout, Some(&result));
        Ok((upload, result))
    }
}
