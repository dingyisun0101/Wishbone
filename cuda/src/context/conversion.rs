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

impl Engine {
    pub fn convert(
        &mut self,
        from: Encoding,
        to: Encoding,
        input: &[u8],
        output: &mut [u8],
    ) -> Result<()> {
        let (src, size) = from.layout()?;
        let (dst, width) = to.layout()?;
        let entries = input.len() / size;
        if !input.len().is_multiple_of(size)
            || entries == 0
            || entries > i32::MAX as usize
            || entries.checked_mul(width) != Some(output.len())
        {
            return Err(Failure::Invalid);
        }
        let count = entries as u32;
        let _bound = self.bind()?;
        let offset = align(input.len())?;
        let status = offset
            .checked_add(align(output.len())?)
            .ok_or(Failure::Capacity)?;
        self.reserve(status.checked_add(8).ok_or(Failure::Capacity)?)?;
        let kernel = self.kernel(None)?;
        let x = self.workspace;
        let z = x + offset as u64;
        let flag = x + status as u64;
        self.inputs = [None, None];
        self.sparse.operator = None;
        // SAFETY: verified layouts and disjoint ranges above. The arguments
        // match convert.cu, the stream is drained before any borrow expires.
        unsafe {
            let mut pending = Pending(Some(self.stream));
            check(dr::cuMemcpyHtoDAsync_v2(
                x,
                input.as_ptr().cast(),
                input.len(),
                self.stream,
            ))?;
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
            check(dr::cuMemcpyDtoH_v2(
                output.as_mut_ptr().cast(),
                z,
                output.len(),
            ))?;
        }
        Ok(())
    }
}
