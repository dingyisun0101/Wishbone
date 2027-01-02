//! Only this entry point can submit a Local plan. Validate all operands,
//! offsets and stack accesses before passing a packed formula to CUDA.
use super::{Destination, Engine, Options};
use crate::{Failure, InputId, Op, Plan, Result};
use zerocopy::IntoBytes;

#[derive(Clone, Copy)]
pub enum Instruction<'a> {
    Sample(&'a [isize]),
    Constant(&'a [u8]),
    Operation(Op),
    Function(RealFunction),
}
/// Real F32/F64 bytecodes. Keep the numeric tags in sync with local.cu.
#[derive(Clone, Copy)]
#[repr(u32)]
pub enum RealFunction {
    Root = 8,
    Abs,
    Square,
    Floor,
    Ceil,
    Round,
    Exp,
    Log,
    Sin,
    Cos,
    NextUp,
    NextDown,
    Hypot = 20,
    Min,
    Max,
    Power,
    Clamp = 24,
}
impl RealFunction {
    fn arity(self) -> usize {
        match self {
            Self::Clamp => 3,
            Self::Hypot | Self::Min | Self::Max | Self::Power => 2,
            _ => 1,
        }
    }
}
#[derive(Clone, Copy, PartialEq)]
#[repr(u32)]
pub enum Border {
    Preserve,
    Periodic,
    Zero,
    Clamp,
    Reflect,
    Repeat,
}
pub struct Formula<'a> {
    pub axes: &'a [(usize, usize, usize, Border)],
    pub steps: &'a [Instruction<'a>],
}
impl Formula<'_> {
    pub(super) fn encode(&self, plan: Plan) -> Result<Vec<u32>> {
        let width = plan.format.width();
        if plan.op != Op::Local
            || plan.rows == 0
            || plan.rows > i32::MAX as usize
            || !matches!(width, 1 | 2 | 4 | 8 | 16 | 32)
        {
            return Err(Failure::Invalid);
        }
        let narrow = |x: usize| u32::try_from(x).map_err(|_| Failure::Invalid);
        let mut code = vec![
            narrow(self.axes.len())?,
            u32::from(
                self.axes
                    .iter()
                    .any(|a| a.3 == Border::Preserve && (a.1 > 0 || a.2 > 0)),
            ),
            narrow(self.steps.len())?,
        ];
        let mut n = 1usize;
        for &(size, lo, hi, border) in self.axes {
            if size == 0 || size > plan.rows {
                return Err(Failure::Invalid);
            }
            n = n.checked_mul(size).ok_or(Failure::Invalid)?;
            code.extend([
                narrow(size)?,
                narrow(lo.min(size))?,
                narrow(hi.min(size))?,
                border as u32,
            ]);
        }
        if n != plan.rows {
            return Err(Failure::Invalid);
        }
        let mut top = 0;
        for &s in self.steps {
            match s {
                Instruction::Sample(delta) if delta.len() == self.axes.len() => {
                    code.push(6);
                    for (&d, &(size, _, _, border)) in delta.iter().zip(self.axes) {
                        let bound = size as isize;
                        let offset = match border {
                            Border::Periodic => d % bound,
                            Border::Reflect if size == 1 => 0,
                            Border::Repeat | Border::Reflect => {
                                // Center a potentially 32-bit unsigned period
                                // so the displacement fits one signed word.
                                let half = size as i64 - i64::from(border == Border::Reflect);
                                let r = (d as i64).rem_euclid(2 * half);
                                (if r > half { r - 2 * half } else { r }) as isize
                            }
                            _ => d.clamp(-bound, bound),
                        };
                        code.push(offset as i32 as u32);
                    }
                    top += 1;
                }
                Instruction::Constant(bytes) if bytes.len() == width => {
                    code.push(7);
                    let start = code.len();
                    code.resize(start + width.div_ceil(4), 0);
                    code[start..].as_mut_bytes()[..width].copy_from_slice(bytes);
                    top += 1;
                }
                Instruction::Function(f)
                    if !plan.format.complex
                        && matches!(
                            plan.format.component,
                            crate::Precision::F32 | crate::Precision::F64
                        )
                        && top >= f.arity() =>
                {
                    code.push(f as u32);
                    top -= f.arity() - 1;
                }
                Instruction::Operation(op @ (Op::Negate | Op::Conjugate)) if top > 0 => {
                    code.push(op as u32)
                }
                Instruction::Operation(
                    op @ (Op::Add | Op::Subtract | Op::Multiply | Op::Divide),
                ) if top >= 2 => {
                    code.push(op as u32);
                    top -= 1;
                }
                _ => return Err(Failure::Invalid),
            }
            if top > 16 {
                return Err(Failure::Capacity);
            }
        }
        if top != 1 {
            return Err(Failure::Invalid);
        }
        let multiple = width.div_ceil(4);
        code.resize(code.len().next_multiple_of(multiple), 0);
        Ok(code)
    }
}
impl Engine {
    pub fn run_local(
        &mut self,
        mut plan: Plan,
        x: &[u8],
        mut output: impl Destination,
        id: Option<InputId>,
        formula: Formula<'_>,
    ) -> Result<(usize, InputId)> {
        let code = formula.encode(plan)?;
        let y = code.as_bytes();
        plan.cols = y.len() / plan.format.width();
        let result = InputId::fresh();
        self.submit(
            plan,
            Some((x, y)),
            [x.len(), y.len()],
            &mut output,
            [id, None],
            Options {
                local: true,
                result: Some(&result),
                ..Default::default()
            },
        )?
        .map(|(_, bytes)| (bytes, result))
        .ok_or(Failure::Invalid)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::{Format, Precision};

    #[test]
    fn reject_malformed_formulas_before_submission() {
        let plan = Plan {
            format: Format {
                component: Precision::F64,
                complex: false,
            },
            op: Op::Local,
            rows: 5,
            inner: 1,
            cols: 1,
            batches: 1,
            library: false,
        };
        use Instruction::*;
        let check = |steps: &[Instruction<'_>]| {
            Formula {
                axes: &[(5, 1, 1, Border::Periodic)],
                steps,
            }
            .encode(plan)
        };
        assert!(check(&[Sample(&[isize::MIN]), Constant(&[0; 8]), Operation(Op::Add)]).is_ok());
        assert!(check(&[Sample(&[1, 0])]).is_err());
        assert!(check(&[Constant(&[0; 4])]).is_err());
        assert!(check(&[Sample(&[0]), Operation(Op::Add)]).is_err());
        assert!(check(&[Operation(Op::Negate)]).is_err());
        assert!(check(&[Sample(&[0]), Operation(Op::Product)]).is_err());
        assert!(check(&[Sample(&[0]); 2]).is_err());
        assert!(matches!(check(&[Sample(&[0]); 17]), Err(Failure::Capacity)));
        let formula = Formula {
            axes: &[(4, 0, 0, Border::Zero)],
            steps: &[Sample(&[0])],
        };
        assert!(formula.encode(plan).is_err());
    }
}
