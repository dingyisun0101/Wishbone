use super::*;
use crate::accelerator::Route;
use nalgebra::{ComplexField, RealField};
use num_traits::Inv;

/// A real eigenvalue and its unit eigenvector. Degenerate eigenspaces have no preferred basis.
pub struct Eigenpair<T: DType> {
    /// Eigenvalue.
    pub value: R<T>,
    /// Corresponding unit vector on the matrix axis.
    pub vector: V<T>,
}
/// Iterative solution and its stopping evidence.
pub struct Convergence<T: DType> {
    /// Last iterate, including on exhaustion.
    pub solution: V<T>,
    /// Norms of the recursive residuals including the initial residual.
    pub history: V<T>,
    /// Recomputed norm of b − Ax.
    pub residual: R<T>,
    /// Absolute stopping threshold.
    pub threshold: R<T>,
    /// Whether the recomputed residual meets the threshold.
    pub converged: bool,
}
impl<T: Precision<Word: RealField>, S: Independent<Matrix<Real, T>>>
    Calculation<Matrix<Real, T>, S>
{
    /// Diagonalize a finite symmetric matrix with identical axes. Return ascending eigenvalues.
    pub fn symmetric_eigenpairs(self) -> Result<Output<Vec<Eigenpair<T>>>> {
        let _place = self.enter(Route::Host("symmetric_eigenpairs"))?;
        let a = self.slot.get();
        a.data.observed("symmetric_eigenpairs", || {
            let [rows, cols] = &a.data.axes;
            check(rows == cols, "a symmetric operator requires identical axes")?;
            let n = rows.len;
            let _memory = space::<T::Word>(n * n, 10)?;
            let entries: Vec<_> = (0..n * n).map(|i| a.data.storage.get(i).parts[0]).collect();
            let pairs = linear::symmetric_eigenpairs(&entries, n).map_err(invalid)?;
            Ok(Output::ready(
                pairs
                    .into_iter()
                    .map(|(x, v)| {
                        Ok(Eigenpair {
                            value: r(x),
                            vector: vector(rows, v)?,
                        })
                    })
                    .collect::<Result<Vec<_>>>()?,
            ))
        })
    }
}
impl<T: Precision, S: Independent<V<T>>> Calculation<Vector<Real, T>, S> {
    /// Solve Ax=b for an SPD operator given this right-hand side. Each callback
    /// must return an image on the same axis. Report exhaustion explicitly.
    pub fn conjugate_gradient(
        self,
        relative: R<T>,
        absolute: R<T>,
        limit: usize,
        mut action: impl FnMut(&V<T>) -> Result<V<T>>,
    ) -> Result<Output<Convergence<T>>> {
        let _place = self.enter(Route::Host("conjugate_gradient"))?;
        let b = self.slot.get();
        b.data.observed("conjugate_gradient", || {
            let a = axis(b);
            let _scratch = space::<T::Word>(a.len, 8)?;
            let _trace = space::<T::Word>(limit.saturating_add(1), 2)?;
            let mut failure = None;
            let report = iterative::conjugate_gradient(
                &real(b),
                relative.parts[0],
                absolute.parts[0],
                limit,
                |x, y| {
                    let image = vector(a, x.to_vec())
                        .and_then(|x| action(&x))
                        .and_then(|v| {
                            check(a == axis(&v), "operator changed its axis")?;
                            Ok(v)
                        });
                    match image {
                        Ok(v) => {
                            for (i, d) in y.iter_mut().enumerate() {
                                *d = v.data.storage.get(i).parts[0]
                            }
                            Ok(())
                        }
                        Err(e) => {
                            failure = Some(e);
                            Err(iterative::SolveError("operator failed"))
                        }
                    }
                },
            )
            .map_err(|e| failure.unwrap_or_else(|| invalid(e)))?;
            Ok(Output::ready(Convergence {
                solution: vector(a, report.solution)?,
                history: vector(&Axis::new(report.history.len(), None), report.history)?,
                residual: r(report.residual),
                threshold: r(report.threshold),
                converged: report.converged,
            }))
        })
    }
    /// Solve Ax=b by Gaussian elimination with partial pivoting. Threshold is an absolute pivot floor.
    pub fn linear_system_solution(
        self,
        matrix: &Matrix<Real, T>,
        threshold: R<T>,
    ) -> Result<Output<V<T>>> {
        let _place = self.enter(Route::Host("linear_system_solution"))?;
        let b = self.slot.get();
        b.data.observed("linear_system_solution", || {
            let [rows, cols] = &matrix.data.axes;
            let n = rows.len;
            let floor = threshold.parts[0];
            check(
                n > 0
                    && n == cols.len
                    && axis(b) == rows
                    && floor.is_finite()
                    && floor >= T::Word::zero(),
                "invalid linear system",
            )?;
            let _memory = space::<T::Word>(n * n, 2)?;
            let mut x = real(b);
            let mut a: Vec<_> = (0..n * n)
                .map(|i| matrix.data.storage.get(i).parts[0])
                .collect();
            check(a.iter().chain(&x).all(|v| v.is_finite()), "nonfinite input")?;
            for k in 0..n {
                let mut p = k;
                for j in k + 1..n {
                    if a[j * n + k].abs() > a[p * n + k].abs() {
                        p = j
                    }
                }
                let pivot = a[p * n + k];
                check(
                    pivot.is_finite() && pivot.abs() > floor,
                    "singular or small pivot",
                )?;
                x.swap(p, k);
                for j in k..n {
                    a.swap(k * n + j, p * n + j)
                }
                for i in k + 1..n {
                    let m = a[i * n + k] / pivot;
                    for j in k + 1..n {
                        let d = m * a[k * n + j];
                        a[i * n + j] -= d;
                    }
                    let d = m * x[k];
                    x[i] -= d;
                }
            }
            for i in (0..n).rev() {
                let dot = (i + 1..n).map(|j| a[i * n + j] * x[j]).sum::<T::Word>();
                x[i] = (x[i] - dot) / a[i * n + i];
            }
            Ok(Output::ready(vector(cols, x)?))
        })
    }
}

mod bands {
    use super::*;
    pub trait Coefficient<T: Precision>: Domain {
        type Value: ComplexField<RealField = T::Word> + Inv<Output = Self::Value> + Copy;
        fn unwrap(v: Scalar<Self, T>) -> Self::Value;
        fn wrap(x: Self::Value) -> Scalar<Self, T>;
    }
    impl<T: Precision<Word: RealField + Inv<Output = <T as crate::dtype::Kernel>::Word>>>
        Coefficient<T> for Real
    {
        type Value = T::Word;
        fn unwrap(v: R<T>) -> T::Word {
            v.parts[0]
        }
        fn wrap(x: T::Word) -> R<T> {
            r(x)
        }
    }
    impl<T: Precision<Word: RealField>> Coefficient<T> for Complex {
        type Value = nalgebra::Complex<T::Word>;
        fn unwrap(v: Scalar<Complex, T>) -> Self::Value {
            let [re, im] = v.parts;
            Self::Value::new(re, im)
        }
        fn wrap(x: Self::Value) -> Scalar<Complex, T> {
            Scalar {
                parts: [x.re, x.im],
            }
        }
    }
}
use bands::Coefficient;
/// A reusable no-pivot factorization for a tridiagonal linear solve or an
/// implicit midpoint update of dy/dt = A y.
pub struct Tridiagonal<D: Coefficient<T>, T: Precision> {
    axis: Axis,
    lu: linear::Tridiagonal<D::Value>,
    increment: Option<[Vec<D::Value>; 3]>,
    _memory: Claim,
}
impl<D: Coefficient<T>, T: Precision> Tridiagonal<D, T> {
    /// Supply lower, main and upper diagonals of A in row order. With a step
    /// h, factor I − h A/2 and retain h A for implicit midpoint evolution.
    /// Without a step, factor A for an ordinary linear solve.
    pub fn factor(
        lower: &[Scalar<D, T>],
        main: &Vector<D, T>,
        upper: &[Scalar<D, T>],
        step: Option<R<T>>,
    ) -> Result<Self> {
        let n = axis(main).len;
        cpu::<T, _>("tridiagonal.factor", n, || {
            check(
                n > 0 && lower.len() == n - 1 && upper.len() == n - 1,
                "tridiagonal lengths",
            )?;
            let _memory = space::<D::Value>(n, 9)?;
            let mut diagonals = [
                lower.iter().copied().map(D::unwrap).collect::<Vec<_>>(),
                (0..n)
                    .map(|i| D::unwrap(main.data.storage.get(i)))
                    .collect(),
                upper.iter().copied().map(D::unwrap).collect(),
            ];
            check(
                diagonals.iter().flatten().all(|x| x.is_finite()),
                "nonfinite entry",
            )?;
            let increment = if let Some(h) = step {
                check(h.parts[0].is_finite(), "invalid integration step")?;
                let scale = D::Value::from_real(h.parts[0]);
                for x in diagonals.iter_mut().flatten() {
                    *x *= scale;
                }
                let delta = diagonals.clone();
                let two = D::Value::one() + D::Value::one();
                for (j, d) in diagonals.iter_mut().enumerate() {
                    for x in d {
                        *x = if j == 1 {
                            D::Value::one()
                        } else {
                            D::Value::zero()
                        } - *x / two;
                    }
                }
                Some(delta)
            } else {
                None
            };
            let [l, d, u] = diagonals;
            let lu = linear::Tridiagonal::factor(&l, &d, &u).map_err(invalid)?;
            Ok(Self {
                axis: axis(main).clone(),
                lu,
                increment,
                _memory,
            })
        })
    }
}
impl<D: Coefficient<T>, T: Precision, S: Slot<Vector<D, T>>> Calculation<Vector<D, T>, S> {
    /// Apply the factored solve or midpoint update specified at preparation.
    pub fn tridiagonal_solution(self, operator: &Tridiagonal<D, T>) -> Result<Next<D, T, S>> {
        self.step(Route::Host("tridiagonal_solution"), |v| {
            v.data.observed("tridiagonal_solution", || {
                check(axis(v) == &operator.axis, "tridiagonal axis mismatch")?;
                let n = axis(v).len;
                let _scratch = space::<D::Value>(n, 2)?;
                let get = |i| D::unwrap(v.data.storage.get(i));
                let mut rhs = crate::storage::buffer(n)?;
                for i in 0..n {
                    let mut x = get(i);
                    if let Some([l, d, u]) = &operator.increment {
                        x *= d[i];
                        if i > 0 {
                            x += l[i - 1] * get(i - 1)
                        }
                        if i + 1 < n {
                            x += u[i] * get(i + 1)
                        }
                    }
                    rhs.push(x);
                }
                operator.lu.solve_in_place(&mut rhs).map_err(invalid)?;
                if operator.increment.is_some() {
                    for (i, x) in rhs.iter_mut().enumerate() {
                        *x += get(i);
                        check(x.is_finite(), "nonfinite midpoint")?
                    }
                }
                let out = Vector::new(
                    axis(v).clone(),
                    Values(rhs.into_iter().map(D::wrap).collect::<Vec<_>>()),
                )?;
                retain::<_, _, S>(v, out)
            })
        })
    }
}
