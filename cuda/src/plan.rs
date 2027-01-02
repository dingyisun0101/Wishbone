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
        if let Self::Integer { bits, .. } = self
            && !matches!(bits, 8 | 16 | 32 | 64 | 128)
        {
            return false;
        }
        if matches!(op, FourierForward | FourierInverse | Norm | Normalize) {
            return matches!(self, Self::F32 | Self::F64);
        }
        if op == Cartesian {
            return self == Self::F64;
        }
        !self.storage_only()
            || matches!(
                op,
                Copy | Negate | Conjugate | Transpose | Adjoint | Diagonal | Min | Max
            )
    }
    /// Whether this supported operation performs arithmetic in a wider format.
    pub fn emulates(self, op: Op) -> bool {
        use Op::*;
        self.short()
            && self.supports(op)
            && !matches!(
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
    /// Host-validated local expression with packed operands.
    Local,
    /// Indexed Philox with a 96-bit prefix per output and a fixed descriptor.
    Sample,
    /// Pairs of binary64 points, one per row, followed by a period vector.
    Cartesian,
    /// Unscaled negative-exponent complex transform.
    FourierForward,
    /// Unscaled positive-exponent complex transform.
    FourierInverse,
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
    /// Allow library products and device-dependent reduction grouping.
    pub library: bool,
}
/// Each counter walks contiguous runs of its own axes. At each run
/// boundary it skips the intervening dimensions of the other counter.
/// A validated 31-bit element count admits at most 30 nontrivial axes,
/// hence at most 15 runs per counter and 14 gaps plus a zero terminator.
#[derive(Clone, Copy)]
#[repr(C)]
struct Counter {
    step: u32,
    gaps: [[u32; 2]; 15],
}

#[derive(Clone, Copy)]
#[repr(C)]
pub(crate) struct Axes([Counter; 2]);
impl Axes {
    pub(crate) const LINEAR: Self = Self(
        [Counter {
            step: 0,
            gaps: [[0; 2]; 15],
        }; 2],
    );
    /// Estimate when parallelism across independent outputs can hide the
    /// latency of a serial scan. Otherwise assign a block to each output.
    pub(crate) fn use_tree(&self, plan: Plan, units: usize) -> bool {
        // Complex arithmetic uses the original fixed crossover. Only real
        // inputs participated in the device schedule sweep.
        let k = plan.inner;
        if plan.format.complex {
            return k >= 256;
        }
        if k < 32 {
            return false;
        }
        if k > 1024 {
            return true;
        }
        // In reproducible mode use a fixed reference width so changing
        // device allocation cannot change the arithmetic grouping.
        let scale = if plan.library { units } else { 32 };
        let c = &self.0[1];
        let width = if c.step != 1 {
            1
        } else if c.gaps[0][0] == 0 {
            k
        } else {
            c.gaps[0][0] as usize
        };
        let single = plan.format.component == Precision::F32;
        let extrema = matches!(plan.op, Op::Min | Op::Max);
        // The innermost run also separates adjacent lanes' reads. The
        // schedule sweep found a larger stride penalty for aligned runs.
        let expensive = if extrema {
            width == 1 || width > 16
        } else {
            width > 16 && width.is_multiple_of(16)
        };
        let groups_per_unit = if single && expensive {
            16 + k / 2
        } else if (single && extrema) || (width.is_multiple_of(8) && !extrema) {
            (16 + k / 3).min(128)
        } else {
            (16 + k / 6).min(80)
        };
        plan.rows < scale.saturating_mul(groups_per_unit)
    }
    pub(crate) fn new(plan: Plan, axes: &[(usize, bool)]) -> Result<Self> {
        if !matches!(plan.op, Op::Sum | Op::ReduceProduct | Op::Min | Op::Max) || plan.batches != 1
        {
            return Err(Failure::Invalid);
        }
        let mut result = Self::LINEAR;
        let mut counts = [0usize; 2];
        let mut sizes = [1usize; 2];
        let mut ends = [0usize; 2];
        let mut stride = 1usize;
        for &(n, reduced) in axes.iter().rev() {
            if n == 1 {
                continue;
            }
            let next = stride
                .checked_mul(n)
                .filter(|&s| s != 0 && s <= i32::MAX as usize)
                .ok_or(Failure::Invalid)?;
            let role = usize::from(reduced);
            let counter = &mut result.0[role];
            if ends[role] == 0 {
                counter.step = stride as u32;
            } else if ends[role] != stride {
                counter.gaps[counts[role]] = [sizes[role] as u32, (stride - ends[role]) as u32];
                counts[role] += 1;
            }
            sizes[role] *= n;
            ends[role] = next;
            stride = next;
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
        if !self.format.component.supports(self.op) {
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
            FourierForward | FourierInverse
                if k == 1
                    && b == 1
                    && c == 1
                    && self.format.complex
                    && matches!(self.format.component, Precision::F32 | Precision::F64) =>
            {
                (r, 0, r)
            }
            Cartesian
                if b == 1
                    && self.format.component == Precision::F64
                    && !self.format.complex
                    && k.is_multiple_of(2)
                    && c == k / 2 + 1 =>
            {
                (left, k / 2, mul(r, c)?)
            }
            Local if k == 1 && b == 1 => (r, c, r),
            Sample
                if k == 1
                    && b == 1
                    && c == 1
                    && !self.format.complex
                    && matches!(
                        self.format.component,
                        Precision::F32 | Precision::F64 | Precision::Integer { bits: 32 | 64, .. }
                    ) =>
            {
                (r, 1, r)
            }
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
        let (left_width, right_width) = if self.op == Sample {
            (12, 32)
        } else {
            (width, width)
        };
        if len_x.checked_mul(left_width) != Some(x)
            || len_y.checked_mul(right_width) != Some(y)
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
    fn sampler_rejects_truncated_counters_and_parameters() {
        let p = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Sample,
            rows: 17,
            inner: 1,
            cols: 1,
            batches: 1,
            library: false,
        };
        assert!(p.check(17 * 12, 32, 17 * 8).is_ok());
        for (x, y, z) in [
            (17 * 12 - 1, 32, 17 * 8),
            (17 * 12, 31, 17 * 8),
            (17 * 12, 32, 17 * 8 - 1),
        ] {
            assert!(p.check(x, y, z).is_err());
        }
        let mut complex = p;
        complex.format.complex = true;
        assert!(complex.check(17 * 12, 32, 17 * 16).is_err());
    }

    #[test]
    fn mapped_policy_keeps_bitwise_grouping_fixed() {
        let p = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Sum,
            rows: 2049,
            inner: 256,
            cols: 1,
            batches: 1,
            library: true,
        };
        let axes = Axes::new(p, &[(64, true), (2049, false), (4, true)]).unwrap();
        assert!(!axes.use_tree(p, 24));
        assert!(axes.use_tree(p, 50));
        let ordered = Plan {
            library: false,
            ..p
        };
        assert_eq!(axes.use_tree(ordered, 24), axes.use_tree(ordered, 50));
    }

    #[test]
    fn alternating_runs_reconstruct_every_offset() {
        let mut plan = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Sum,
            rows: 1,
            inner: 1,
            cols: 1,
            batches: 1,
            library: false,
        };
        let offset = |counter: Counter, index: u32| {
            let mut pos = index * counter.step;
            for [period, gap] in counter.gaps {
                if period == 0 {
                    break;
                }
                pos += index / period * gap;
            }
            pos
        };
        let sizes = [2, 3, 1, 2, 3, 1, 2, 3];
        let total = sizes.iter().product::<usize>();
        for mask in 0..1usize << sizes.len() {
            let axes: [_; 8] = std::array::from_fn(|j| (sizes[j], mask & (1 << j) != 0));
            plan.rows = axes.iter().filter(|x| !x.1).map(|x| x.0).product();
            plan.inner = total / plan.rows;
            let Axes([group, term]) = Axes::new(plan, &axes).unwrap();
            for flat in 0..total {
                let mut parts = [0; 2];
                let mut stride = total;
                for (n, r) in axes {
                    stride /= n;
                    let i = &mut parts[usize::from(r)];
                    *i = *i * n + (flat / stride) % n;
                }
                assert_eq!(
                    offset(group, parts[0] as u32) + offset(term, parts[1] as u32),
                    flat as u32
                );
            }
        }
        plan.rows = 1 << 15;
        plan.inner = 1 << 15;
        let axes: [_; 30] = std::array::from_fn(|i| (2, i % 2 == 1));
        let Axes([g, t]) = Axes::new(plan, &axes).unwrap();
        assert_eq!(offset(g, 32767) + offset(t, 32767), (1 << 30) - 1);
        plan.rows = i32::MAX as usize;
        plan.inner = 1;
        assert!(Axes::new(plan, &[(i32::MAX as usize, false)]).is_ok());
        plan.inner = 2;
        assert!(Axes::new(plan, &[(i32::MAX as usize, false), (2, true)]).is_err());
    }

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
        assert_eq!(axes.0[0].step, 2);
        assert_eq!(axes.0[1].step, 1);
        assert_eq!(axes.0[1].gaps[0], [2, 4]);
        let adjacent = Axes::new(p, &[(2, true), (1, false), (2, true), (3, false)]).unwrap();
        assert_eq!(adjacent.0[1].step, 3);
        assert_eq!(adjacent.0[1].gaps[0], [0; 2]);
        let merged = Axes::new(
            Plan {
                rows: 15,
                inner: 8,
                ..p
            },
            &[(2, true), (2, true), (3, false), (5, false), (2, true)],
        )
        .unwrap();
        assert_eq!(merged.0[0].step, 2);
        assert_eq!(merged.0[1].gaps[0], [2, 28]);
        assert_eq!(merged.0[1].gaps[1], [0; 2]);
        assert!(Axes::new(p, &[(4, false), (3, true)]).is_err());
        assert!(Axes::new(p, &[(4, true), (3, false), (0, true)]).is_err());
        assert!(Axes::new(p, &[(2, true); 32]).is_err());
        assert!(Axes::new(p, &[(usize::MAX, true)]).is_err());
        p.op = Op::Product;
        assert!(Axes::new(p, &valid).is_err());
    }
}
