//! Every byte length and launch extent is checked before crossing the driver ABI.
use crate::{Failure, Result};

#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub enum Precision {
    F8E4M3FN,
    F128,
    F8E5M2,
    F16,
    BF16,
    F32,
    F64,
    Integer { bits: u32, signed: bool },
}
impl Precision {
    pub fn storage_only(self) -> bool {
        matches!(self, Self::F8E4M3FN | Self::F128)
    }
    pub fn supports(self, op: Op) -> bool {
        use Op::*;
        !self.storage_only()
            || matches!(
                op,
                Copy | Negate | Conjugate | Transpose | Adjoint | Diagonal | Min | Max
            )
    }
    pub fn short(self) -> bool {
        matches!(self, Self::F8E5M2 | Self::F16 | Self::BF16)
    }
    pub fn bytes(self) -> usize {
        match self {
            Self::F8E4M3FN | Self::F8E5M2 => 1,
            Self::F128 => 16,
            Self::BF16 | Self::F16 => 2,
            Self::F32 => 4,
            Self::F64 => 8,
            Self::Integer { bits, .. } => (bits / 8) as usize,
        }
    }
    pub(crate) fn cuda(self) -> &'static str {
        match self {
            Self::F8E4M3FN | Self::F8E5M2 => "unsigned char",
            Self::F128 => "unsigned __int128",
            Self::BF16 | Self::F16 => "unsigned short",
            Self::F32 => "float",
            Self::F64 => "double",
            Self::Integer { bits, signed } => match (bits, signed) {
                (8, true) => "signed char",
                (8, false) => "unsigned char",
                (16, true) => "short",
                (16, false) => "unsigned short",
                (32, true) => "int",
                (32, false) => "unsigned int",
                (64, true) => "long long",
                (64, false) => "unsigned long long",
                (128, true) => "__int128",
                (128, false) => "unsigned __int128",
                _ => unreachable!("validated by plan"),
            },
        }
    }
}
#[derive(Clone, Copy, Debug, PartialEq, Eq, Hash)]
pub struct Format {
    pub component: Precision,
    pub complex: bool,
}
impl Format {
    pub fn width(self) -> usize {
        self.component.bytes() * (1 + usize::from(self.complex))
    }
}
/// Kernel codes also appear in kernels.cu. A product consumes row-major A and B.
#[derive(Clone, Copy, Debug, PartialEq, Eq)]
#[repr(u32)]
pub enum Op {
    Add,
    Subtract,
    Multiply,
    Divide,
    Negate,
    Conjugate,
    Copy,
    Product,
    Transpose,
    Adjoint,
    Sum,
    ReduceProduct,
    Min,
    Max,
    Norm,
    Normalize,
    Inner,
    InnerLeft,
    InnerRight,
    Outer,
    OuterLeft,
    OuterRight,
    Cross,
    Trace,
    Diagonal,
    ColumnSum,
    Determinant,
    /// One row-major matrix applied to each of batches column vectors.
    SharedMatrix,
}
#[derive(Debug, Clone, Copy)]
pub struct Plan {
    pub format: Format,
    pub op: Op,
    /// For products A is rows by inner and B is inner by columns.
    /// For reductions each of rows groups has inner entries.
    pub rows: usize,
    pub inner: usize,
    pub cols: usize,
    pub batches: usize,
    /// Allow the library product where the requested numerical contract permits it.
    pub library: bool,
}
/// Compact canonical index map. Each nontrivial dimension consumes at
/// least one bit of a validated 31-bit element count. The low bit selects
/// the reduced index. The trailing zero terminates the map.
#[derive(Clone, Copy, Default)]
#[repr(C)]
pub(crate) struct Axes([u32; 32]);
impl Axes {
    pub(crate) const LINEAR: Self = Self([0; 32]);
    pub(crate) fn new(plan: Plan, axes: &[(usize, bool)]) -> Result<Self> {
        if !matches!(plan.op, Op::Sum | Op::ReduceProduct | Op::Min | Op::Max) || plan.batches != 1
        {
            return Err(Failure::Invalid);
        }
        let mut result = Self::default();
        let mut count = 0;
        let mut sizes = [1usize; 2];
        for &(n, reduced) in axes.iter().rev() {
            if n == 1 {
                continue;
            }
            if n == 0 || n > i32::MAX as usize || count >= 31 {
                return Err(Failure::Invalid);
            }
            let size = &mut sizes[usize::from(reduced)];
            *size = size
                .checked_mul(n)
                .filter(|s| *s <= i32::MAX as usize)
                .ok_or(Failure::Invalid)?;
            result.0[count] = ((n as u32) << 1) | u32::from(reduced);
            count += 1;
        }
        if sizes != [plan.rows, plan.inner] {
            return Err(Failure::Invalid);
        }
        Ok(result)
    }
}
#[derive(Debug, Clone, Copy)]
pub(crate) struct Shape {
    pub n: u32,
    pub y: u32,
    pub rows: u32,
    pub inner: u32,
    pub cols: u32,
}
impl Plan {
    pub(crate) fn check(self, x: usize, y: usize, out: usize) -> Result<Shape> {
        use Op::*;
        if let Precision::Integer { bits, .. } = self.format.component
            && (!matches!(bits, 8 | 16 | 32 | 64 | 128) || matches!(self.op, Norm | Normalize))
        {
            return Err(Failure::Invalid);
        }
        if !self.format.component.supports(self.op)
            || (self.format.component.short() && matches!(self.op, Norm | Normalize))
        {
            return Err(Failure::Invalid);
        }
        let width = self.format.width();
        let (r, k, c, b) = (self.rows, self.inner, self.cols, self.batches);
        if [r, k, c, b]
            .iter()
            .any(|&n| n == 0 || n > i32::MAX as usize)
        {
            return Err(Failure::Invalid);
        }
        let mul = |a: usize, b: usize| {
            a.checked_mul(b)
                .filter(|&v| v <= i32::MAX as usize)
                .ok_or(Failure::Invalid)
        };
        let group = mul(r, b)?;
        let left = mul(if self.op == SharedMatrix { r } else { group }, k)?;
        let (len_x, len_y, len_out) = match self.op {
            Add | Subtract | Multiply | Divide => (left, if y == width { 1 } else { left }, left),
            Copy | Negate | Conjugate => (left, 0, left),
            Product => (left, mul(mul(b, k)?, c)?, mul(group, c)?),
            SharedMatrix if c == 1 => (left, mul(b, k)?, group),
            Transpose | Adjoint => (left, 0, left),
            ColumnSum if b == 1 => (left, 0, group),
            Sum | ReduceProduct | Min | Max | Norm => (left, 0, group),
            Normalize => (left, 0, left),
            Inner | InnerLeft | InnerRight => (left, left, group),
            Outer | OuterLeft | OuterRight => (group, mul(c, b)?, mul(group, c)?),
            Cross if k == 3 => (left, left, left),
            Determinant if r == k && c == 1 => (left, 0, b),
            Trace | Diagonal if r == k => (left, 0, if self.op == Trace { b } else { group }),
            _ => return Err(Failure::Invalid),
        };
        if self.format.complex && matches!(self.op, Min | Max) {
            return Err(Failure::Invalid);
        }
        let output_width = if self.op == Norm {
            self.format.component.bytes()
        } else {
            width
        };
        if len_x.checked_mul(width) != Some(x)
            || len_y.checked_mul(width) != Some(y)
            || len_out.checked_mul(output_width) != Some(out)
        {
            return Err(Failure::Invalid);
        }
        Ok(Shape {
            n: len_out as u32,
            y: len_y as u32,
            rows: r as u32,
            inner: k as u32,
            cols: c as u32,
        })
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn reduction_axes_must_cover_input_and_output_exactly() {
        let mut p = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Sum,
            rows: 3,
            inner: 4,
            cols: 1,
            batches: 1,
            library: false,
        };
        let valid = [(2, true), (3, false), (1, false), (2, true)];
        let axes = Axes::new(p, &valid).unwrap();
        assert_eq!(axes.0[..4], [5, 6, 5, 0]);
        assert!(Axes::new(p, &[(4, false), (3, true)]).is_err());
        assert!(Axes::new(p, &[(4, true), (3, false), (0, true)]).is_err());
        assert!(Axes::new(p, &[(2, true); 32]).is_err());
        assert!(Axes::new(p, &[(usize::MAX, true)]).is_err());
        p.op = Op::Product;
        assert!(Axes::new(p, &valid).is_err());
    }
}
