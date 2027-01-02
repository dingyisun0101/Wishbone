//! A single symbolic builder describes the entire fixed product of axes.
//! Only the chosen leaf is evaluated. Leaves contain no per-entry callbacks.
use crate::accelerator::Route;
use crate::{
    Axis, Coordinate, DType, Domain, Expression, Index, Initial, ObjectId, Reason, Result, Scalar,
    Storage, cpu,
    index::{coords, position, problem},
    local::Step,
    memory::Allocation,
    runtime::Owner,
    storage::buffer,
};
use std::sync::OnceLock;

/// Symbol for one visible axis in an initialization formula.
#[derive(Clone, Copy)]
pub struct Symbol {
    scope: ObjectId,
    axis: usize,
}

/// One occurrence of a symbol, an explicit position or an active identity.
pub struct Operand(Target);
enum Target {
    Symbol(Symbol),
    Position(usize),
    Identity(Index),
}
impl From<&Symbol> for Operand {
    fn from(s: &Symbol) -> Self {
        Self(Target::Symbol(*s))
    }
}
impl From<&Coordinate<'_>> for Operand {
    fn from(c: &Coordinate<'_>) -> Self {
        Self(match *c {
            Coordinate::Position(p) => Target::Position(p),
            Coordinate::Identity(id) => Target::Identity(id.clone()),
        })
    }
}

/// An index comparison whose axes are validated by the receiving constructor.
pub struct Equality(Symbol, Operand);
impl Symbol {
    /// Compare identities for labelled axes, or one-based positions otherwise.
    pub fn equal(&self, rhs: impl Into<Operand>) -> Equality {
        Equality(*self, rhs.into())
    }
}

/// A conditional tree or a typed expression independent of the indices.
pub struct FormulaValue<D: Domain, T: DType>(Node<D, T>);
enum Node<D: Domain, T: DType> {
    Leaf(Expression<D, T, 0>, OnceLock<Result<Scalar<D, T>>>),
    Select(Equality, Box<[FormulaValue<D, T>; 2]>),
}
impl<D: Domain, T: DType> From<&Scalar<D, T>> for FormulaValue<D, T> {
    fn from(x: &Scalar<D, T>) -> Self {
        Expression::from(x).into()
    }
}
impl<D: Domain, T: DType> From<Expression<D, T, 0>> for FormulaValue<D, T> {
    fn from(x: Expression<D, T, 0>) -> Self {
        Self(Node::Leaf(x, OnceLock::new()))
    }
}
impl Equality {
    /// Select the first alternative on equality, and the second otherwise.
    pub fn choose<D: Domain, T: DType>(
        self,
        yes: impl Into<FormulaValue<D, T>>,
        no: impl Into<FormulaValue<D, T>>,
    ) -> FormulaValue<D, T> {
        FormulaValue(Node::Select(self, Box::new([yes.into(), no.into()])))
    }
}

/// An initialization request bound to a fixed number of visible axes.
pub struct IndexFormula<D: Domain, T: DType, const N: usize> {
    scope: ObjectId,
    value: FormulaValue<D, T>,
}

/// Build one typed expression from the supplied axes in logical order.
///
/// The number of symbols must match the tensor order and both
/// alternatives must use a single explicit domain and dtype.
///
/// ```compile_fail
/// use wishbone::prelude::*;
/// fn wrong_rank(a:Axis, x:&Scalar<Real,F64>) -> wishbone::Result<()> {
///     let _: Vector<Real,F64> = Vector::new(a, Formula(|[i,j]| i.equal(&j).choose(x,x)))?;
///     Ok(())
/// }
/// ```
/// ```compile_fail
/// use wishbone::prelude::*;
/// fn mixed(a:Axis, x:&Scalar<Real,F32>, y:&Scalar<Real,F64>) -> wishbone::Result<()> {
///     let _: Vector<Real,F32> = Vector::new(a, Formula(|[i]| i.equal(&Position(1)).choose(x,y)))?;
///     Ok(())
/// }
/// ```
#[allow(non_snake_case)]
pub fn Formula<D: Domain, T: DType, const N: usize, V: Into<FormulaValue<D, T>>>(
    build: impl FnOnce([Symbol; N]) -> V,
) -> IndexFormula<D, T, N> {
    let scope = ObjectId::fresh();
    let value = build(std::array::from_fn(|axis| Symbol { scope, axis })).into();
    IndexFormula { scope, value }
}

impl<D: Domain, T: DType> FormulaValue<D, T> {
    fn validate(&mut self, scope: ObjectId, axes: &[Axis]) -> Result<()> {
        let (left, target, branches) = match &mut self.0 {
            Node::Leaf(expr, _) => {
                if expr.0.iter().any(|s| matches!(s, Step::Sample(_))) {
                    return Err(problem(
                        Reason::Mismatch,
                        "initializer cannot sample another expression",
                    ));
                }
                return Ok(());
            }
            Node::Select(Equality(left, Operand(target)), branches) => (left, target, branches),
        };
        let axis = |s: &Symbol| {
            if s.scope == scope {
                Ok(&axes[s.axis])
            } else {
                Err(problem(
                    Reason::Mismatch,
                    "index symbol belongs to another formula",
                ))
            }
        };
        let a = axis(left)?;
        match target {
            Target::Symbol(s) => {
                if a.set_id() != axis(s)?.set_id() {
                    return Err(problem(
                        Reason::Mismatch,
                        "equality needs indices of the same set",
                    ));
                }
            }
            Target::Position(p) => {
                position(*p, a.len)?;
            }
            Target::Identity(id) => *target = Target::Position(a.position(id)? + 1),
        }
        for branch in branches.iter_mut() {
            branch.validate(scope, axes)?;
        }
        Ok(())
    }
    fn at(&self, axes: &[Axis], pos: &[usize]) -> Result<Scalar<D, T>> {
        match &self.0 {
            Node::Leaf(x, cache) => cache.get_or_init(|| evaluate(x)).clone(),
            Node::Select(Equality(left, Operand(target)), branches) => {
                let i = left.axis;
                let yes = match target {
                    Target::Position(p) => pos[i] == *p,
                    Target::Identity(_) => unreachable!("resolved before allocation"),
                    Target::Symbol(s) => {
                        let j = s.axis;
                        if let (Some(a), Some(b)) =
                            (axes[i].describe().indices, axes[j].describe().indices)
                        {
                            a[pos[i] - 1] == b[pos[j] - 1]
                        } else {
                            pos[i] == pos[j]
                        }
                    }
                };
                branches[usize::from(!yes)].at(axes, pos)
            }
        }
    }
}

fn evaluate<D: Domain, T: DType>(expr: &Expression<D, T, 0>) -> Result<Scalar<D, T>> {
    let mut stack: Vec<Scalar<D, T>> = buffer(expr.0.len())?;
    for &step in &expr.0 {
        match step {
            Step::Constant(k) => stack.push(k),
            Step::Sample(_) => unreachable!("validated initializer"),
            Step::Binary(op) => {
                let b = stack.pop().expect("typed operand");
                let a = stack.pop().expect("typed operand");
                stack.push(a.binary(op, b)?);
            }
            Step::Function(f) => {
                let begin = stack.len() - f.arity();
                let result = f.evaluate(&stack[begin..])?;
                stack.truncate(begin);
                stack.push(result);
            }
            Step::Negate | Step::Conjugate => {
                let x = stack.pop().expect("typed operand");
                stack.push(if matches!(step, Step::Negate) {
                    x.negated()?
                } else {
                    x.conjugate()?
                });
            }
        }
    }
    Ok(stack[0])
}

/// Accepted sources of tensor contents, including symbolic index formulas.
pub trait Contents<D: Domain, T: DType, const N: usize> {
    #[doc(hidden)]
    fn initialize<R>(
        self,
        axes: &[Axis; N],
        length: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R>;
}
impl<D: Domain, T: DType, const N: usize, I: Into<Initial<D, T>>> Contents<D, T, N> for I {
    fn initialize<R>(
        self,
        _: &[Axis; N],
        n: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R> {
        finish(Storage::build(n, self.into())?)
    }
}
impl<D: Domain, T: DType, const N: usize> Contents<D, T, N> for IndexFormula<D, T, N> {
    fn initialize<R>(
        mut self,
        axes: &[Axis; N],
        n: usize,
        finish: impl FnOnce(Storage<D, T>) -> Result<R>,
    ) -> Result<R> {
        self.value.validate(self.scope, axes)?;
        let _scope = crate::accelerator::enter(
            crate::policy::selection(),
            Route::Host("initialize_by_formula"),
        )?;
        let mut data = Allocation::output(n)?;
        cpu::blocks(&mut data, cpu::GRAIN, 1, |start, chunk| {
            for (k, out) in chunk.iter_mut().enumerate() {
                let pos = coords(axes, start + k);
                *out = self.value.at(axes, &pos).map_err(|e| e.at(pos.to_vec()))?;
            }
            Ok(())
        })?;
        finish(Storage::allocated(Owner::fresh(), data))
    }
}
