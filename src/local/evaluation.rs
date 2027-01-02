//! Scalar interpreter shared by ordinary and prepared CPU execution.
use super::{Boundary, Program, Step};
use crate::{Axis, DType, Domain, Error, Scalar, dtype::Op};

impl<D: Domain, T: DType, const N: usize> Program<D, T, N> {
    pub(crate) fn stack_depth(&self) -> usize {
        let (mut depth, mut peak) = (0usize, 0);
        for step in &self.code {
            match step {
                Step::Sample(_) | Step::Constant(_) => depth += 1,
                Step::Binary(_) => depth -= 1,
                Step::Function(f) => depth -= f.arity() - 1,
                _ => {}
            }
            peak = peak.max(depth);
        }
        debug_assert_eq!(depth, 1);
        peak
    }

    // Keep allocation and diagnostics with the caller. The prepared path rejects
    // functions up front and returns arithmetic reasons without formatting them.
    #[inline]
    pub(crate) fn evaluate_component<E>(
        &self,
        axes: &[Axis; N],
        position: (usize, [usize; N]),
        stack: &mut [Scalar<D, T>],
        get: impl Fn(usize) -> Scalar<D, T>,
        binary: impl Fn(Scalar<D, T>, Op, Scalar<D, T>) -> Result<Scalar<D, T>, E>,
        error: impl Fn(Error) -> E,
    ) -> Result<Scalar<D, T>, E> {
        let (i, c) = position;
        if (0..N).any(|d| {
            self.boundary[d] == Boundary::PRESERVE
                && (c[d] <= self.before[d] || axes[d].len - c[d] < self.after[d])
        }) {
            return Ok(get(i));
        }
        let mut top = 0;
        for &step in &self.code {
            match step {
                Step::Sample(delta) => {
                    let mut j = 0;
                    let mut valid = true;
                    for d in 0..N {
                        let n = axes[d].len;
                        let a = (c[d] - 1) as i128 + delta[d] as i128;
                        let Some(k) = self.boundary[d].position(a, n) else {
                            valid = false;
                            break;
                        };
                        j = j * n + k;
                    }
                    stack[top] = if valid { get(j) } else { Scalar::zero() };
                    top += 1;
                }
                Step::Constant(k) => {
                    stack[top] = k;
                    top += 1;
                }
                Step::Binary(op) => {
                    top -= 1;
                    stack[top - 1] = binary(stack[top - 1], op, stack[top])?;
                }
                Step::Function(f) => {
                    let start = top - f.arity();
                    stack[start] = f.evaluate(&stack[start..top]).map_err(&error)?;
                    top = start + 1;
                }
                Step::Negate => stack[top - 1] = stack[top - 1].negated().map_err(&error)?,
                Step::Conjugate => stack[top - 1] = stack[top - 1].conjugate().map_err(&error)?,
            }
        }
        Ok(stack[0])
    }
}
