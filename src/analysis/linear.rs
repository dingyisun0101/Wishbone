//! Direct linear solves and dense symmetric spectra.
use super::iterative::SolveError;
use nalgebra::{DMatrix, linalg::SymmetricEigen};

/// Return ascending eigenvalues and corresponding unit columns of a real,
/// symmetric row-major square matrix. Degenerate eigenspaces have no preferred
/// basis. Compare their subspaces, not the signs of individual eigenvectors.
pub fn symmetric_eigenpairs<R: nalgebra::RealField + Copy>(
    matrix: &[R],
    n: usize,
) -> Result<Vec<(R, Vec<R>)>, SolveError> {
    if n == 0 || n.checked_mul(n) != Some(matrix.len()) || matrix.iter().any(|x| !x.is_finite()) {
        return Err(SolveError("expected a nonempty finite square matrix"));
    }
    for i in 0..n {
        if (0..i).any(|j| matrix[i * n + j] != matrix[j * n + i]) {
            return Err(SolveError("matrix is not symmetric"));
        }
    }
    let decomposition = SymmetricEigen::try_new(
        DMatrix::from_row_slice(n, n, matrix),
        R::default_epsilon(),
        n.saturating_mul(128),
    )
    .ok_or(SolveError("symmetric eigensolver did not converge"))?;
    if !decomposition
        .eigenvalues
        .iter()
        .chain(decomposition.eigenvectors.iter())
        .all(|x| x.is_finite())
    {
        return Err(SolveError("nonfinite symmetric eigensystem"));
    }
    let mut pairs: Vec<_> = decomposition
        .eigenvalues
        .iter()
        .enumerate()
        .map(|(j, &value)| {
            (
                value,
                decomposition.eigenvectors.column(j).as_slice().to_vec(),
            )
        })
        .collect();
    pairs.sort_by(|a, b| a.0.partial_cmp(&b.0).expect("finite spectrum"));
    Ok(pairs)
}

/// LU factors without pivoting.
#[derive(Clone, Debug)]
pub struct Tridiagonal<T> {
    lower: Vec<T>,
    inverse: Vec<T>,
    upper: Vec<T>,
}
impl<T: nalgebra::ComplexField + Copy + num_traits::Inv<Output = T>> Tridiagonal<T> {
    /// Supply n-1 subdiagonal entries, n diagonal entries and n-1
    /// superdiagonal entries in row order. Reject zero and nonfinite pivots.
    pub fn factor(lower: &[T], diagonal: &[T], upper: &[T]) -> Result<Self, SolveError> {
        if diagonal.is_empty() || lower.len() != diagonal.len() - 1 || upper.len() != lower.len() {
            return Err(SolveError("tridiagonal shape mismatch"));
        }
        let mut inverse = Vec::with_capacity(diagonal.len());
        for (i, &d) in diagonal.iter().enumerate() {
            let pivot = if i == 0 {
                d
            } else {
                d - lower[i - 1] * upper[i - 1] * inverse[i - 1]
            };
            if !pivot.is_finite() || pivot.is_zero() {
                return Err(SolveError("invalid tridiagonal pivot"));
            }
            let inv = pivot.inv();
            if !inv.is_finite() || inv.is_zero() {
                return Err(SolveError("unrepresentable inverse pivot"));
            }
            inverse.push(inv);
        }
        Ok(Self {
            lower: lower.to_vec(),
            inverse,
            upper: upper.to_vec(),
        })
    }

    /// Overwrite one right-hand side with its solution without allocating.
    /// On arithmetic failure the workspace may contain partial results.
    pub fn solve_in_place(&self, rhs: &mut [T]) -> Result<(), SolveError> {
        if rhs.len() != self.inverse.len() {
            return Err(SolveError("right-hand side length mismatch"));
        }
        rhs[0] *= self.inverse[0];
        for i in 1..rhs.len() {
            rhs[i] = (rhs[i] - self.lower[i - 1] * rhs[i - 1]) * self.inverse[i];
        }
        for i in (0..self.upper.len()).rev() {
            rhs[i] -= self.inverse[i] * self.upper[i] * rhs[i + 1];
        }
        if rhs.iter().any(|x| !x.is_finite()) {
            return Err(SolveError("nonfinite tridiagonal solution"));
        }
        Ok(())
    }
}
