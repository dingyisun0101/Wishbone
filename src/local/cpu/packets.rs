//! Lower a multidimensional displacement to a single stride for interior
//! runs. For each run, interpret a formula once per group of eight packets.
//! The scalar evaluator handles crossed boundaries, tails and deep stacks.
use super::*;
use crate::Axis;

pub(super) fn strides<D: Domain, T: DType, const N: usize>(
    p: &Program<D, T, N>,
    axes: &[Axis; N],
) -> Option<Vec<isize>> {
    if (0..N).any(|i| p.before[i].saturating_add(p.after[i]) >= axes[i].len) {
        return None;
    }
    Some(
        p.code
            .iter()
            .map(|s| match s {
                Step::Sample(d) => axes
                    .iter()
                    .zip(d)
                    .fold(0isize, |j, (a, &delta)| j * a.len as isize + delta),
                _ => 0,
            })
            .collect(),
    )
}

pub(super) fn interior<D: Domain, T: DType, const N: usize>(
    p: &Program<D, T, N>,
    axes: &[Axis; N],
    pos: &[usize; N],
    len: usize,
) -> usize {
    if p.before == [0; N] && p.after == [0; N] {
        return len;
    }
    if (0..N).any(|d| pos[d] <= p.before[d] || axes[d].len - pos[d] < p.after[d]) {
        return 0;
    }
    let last = N - 1;
    len.min(axes[last].len - pos[last] + 1 - p.after[last])
}

macro_rules! run {
    ($name:ident,$f:ty,$v:ty,$width:literal) => {
        pub(super) fn $name<D: Domain, T: DType, const N: usize>(
            input: &[Scalar<D, T>],
            dest: &mut [Scalar<D, T>],
            start: usize,
            p: &Program<D, T, N>,
            strides: &[isize],
        ) -> usize {
            const BATCH: usize = 8;
            const ITEMS: usize = BATCH * $width;
            let src = <[$f]>::ref_from_bytes(input.as_bytes()).unwrap();
            let dst = <[$f]>::mut_from_bytes(dest.as_mut_bytes()).unwrap();
            let batches = dst.as_chunks_mut::<ITEMS>().0;
            if batches.is_empty() {
                return 0;
            }
            runtime::used_simd();
            let mut stack = [[<$v>::splat(0.0); BATCH]; 8];
            for (i, batch) in batches.iter_mut().enumerate() {
                let mut top = 0;
                for (step, &shift) in p.code.iter().zip(strides) {
                    match step {
                        Step::Sample(_) => {
                            let origin = (start + i * ITEMS).checked_add_signed(shift).unwrap();
                            for (packet, values) in stack[top]
                                .iter_mut()
                                .zip(src[origin..origin + ITEMS].as_chunks::<$width>().0)
                            {
                                *packet = <$v>::from(*values);
                            }
                            top += 1;
                        }
                        Step::Constant(k) => {
                            stack[top] =
                                [<$v>::splat(<$f>::read_from_bytes(k.as_bytes()).unwrap()); BATCH];
                            top += 1;
                        }
                        Step::Binary(op) => {
                            top -= 1;
                            let (lhs, rhs) = stack.split_at_mut(top);
                            let a = &mut lhs[top - 1];
                            let b = &rhs[0];
                            match op {
                                Op::Add => {
                                    for i in 0..BATCH {
                                        a[i] += b[i];
                                    }
                                }
                                Op::Subtract => {
                                    for i in 0..BATCH {
                                        a[i] -= b[i];
                                    }
                                }
                                Op::Multiply => {
                                    for i in 0..BATCH {
                                        a[i] *= b[i];
                                    }
                                }
                                Op::Divide => {
                                    for i in 0..BATCH {
                                        a[i] /= b[i];
                                    }
                                }
                            }
                        }
                        Step::Negate => {
                            for v in &mut stack[top - 1] {
                                *v ^= <$v>::splat(-0.0);
                            }
                        }
                        Step::Conjugate => {}
                        Step::Function(_) => {
                            unreachable!("checked functions use scalar evaluation")
                        }
                    }
                }
                for (v, y) in stack[0].iter().zip(batch.as_chunks_mut::<$width>().0) {
                    *y = v.to_array();
                }
            }
            batches.len() * ITEMS
        }
    };
}
run!(single, f32, wide::f32x8, 8);
run!(double, f64, wide::f64x4, 4);
