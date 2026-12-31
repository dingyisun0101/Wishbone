//! Fixed sparse references. Both products include full host results. All
//! layouts and immutable vectors are built anew during each sample's setup.
use crate::runner::{Trial, native};
use wishbone::Result;

struct Rows {
    offsets: Vec<i32>,
    columns: Vec<i32>,
    values: Vec<f64>,
}

impl Rows {
    fn new(n: usize, transpose: bool) -> Self {
        let mut columns = Vec::with_capacity(2 * n);
        let mut values = Vec::with_capacity(2 * n);
        for i in 0..n {
            let j = if transpose {
                (i + n - 1) % n
            } else {
                (i + 1) % n
            };
            let mut entries = [(i, 2.), (j, -1.)];
            entries.sort_unstable_by_key(|v| v.0);
            for (col, a) in entries {
                columns.push(i32::try_from(col).unwrap());
                values.push(a);
            }
        }
        Self {
            offsets: (0..=n).map(|i| i32::try_from(2 * i).unwrap()).collect(),
            columns,
            values,
        }
    }

    fn multiply(&self, x: &[f64]) -> Vec<f64> {
        use rayon::prelude::*;
        let row = |i: usize| {
            let range = self.offsets[i] as usize..self.offsets[i + 1] as usize;
            let mut sum = 0.;
            for j in range {
                sum += self.values[j] * x[self.columns[j] as usize];
            }
            sum
        };
        let rows = 0..self.offsets.len() - 1;
        if rayon::current_num_threads() == 1 {
            rows.map(row).collect()
        } else {
            rows.into_par_iter().with_min_len(1024).map(row).collect()
        }
    }
}

pub fn csr(t: &Trial, shape: &[usize], expected: &[f64], dual: &[f64]) -> Result<()> {
    let n = shape[0];
    t.run(
        shape,
        || Ok((Rows::new(n, false), Rows::new(n, true), native(n))),
        |(a, b, x)| Ok((a.multiply(x), b.multiply(x))),
        |_, (y, z), _| {
            assert_eq!(y, expected);
            assert_eq!(z, dual);
            Ok(())
        },
    )
}

/// Stronger reference when the differential operator is known in advance.
/// The two returned arrays have the same endpoints and orientation as CSR.
pub fn stencil(t: &Trial, shape: &[usize], expected: &[f64], dual: &[f64]) -> Result<()> {
    use rayon::prelude::*;
    let n = shape[0];
    let apply = |x: &[f64], shift: usize| {
        let center = &x[1..1 + n];
        let neighbor = &x[shift..shift + n];
        if rayon::current_num_threads() == 1 {
            center
                .iter()
                .zip(neighbor)
                .map(|(a, b)| 2.0 * a - b)
                .collect::<Vec<_>>()
        } else {
            center
                .par_iter()
                .zip(neighbor)
                .with_min_len(2048)
                .map(|(a, b)| 2.0 * a - b)
                .collect()
        }
    };
    t.run(
        shape,
        || {
            // The input stays fixed for a sample. Build periodic ghost cells
            // once so the direct reference can use two contiguous streams.
            let x = native(n);
            let mut padded = Vec::with_capacity(n + 2);
            padded.push(x[n - 1]);
            padded.extend_from_slice(&x);
            padded.push(x[0]);
            Ok(padded)
        },
        |x| Ok((apply(x, 2), apply(x, 0))),
        |_, (y, z), _| {
            assert_eq!(y, expected);
            assert_eq!(z, dual);
            Ok(())
        },
    )
}

pub fn library(t: &Trial, shape: &[usize], expected: &[f64], dual: &[f64]) -> Result<()> {
    use faer::{
        Accum, MatMut, MatRef, Par,
        sparse::{SparseRowMat, Triplet, linalg::matmul::sparse_dense_matmul},
    };
    let n = shape[0];
    let workers = rayon::current_num_threads();
    let par = if workers > 1 {
        Par::rayon(workers)
    } else {
        Par::Seq
    };
    t.run(
        shape,
        || {
            let mut entries = Vec::with_capacity(2 * n);
            for i in 0..n {
                let r = u32::try_from(i).unwrap();
                entries.push(Triplet::new(r, r, 2.));
                entries.push(Triplet::new(r, u32::try_from((i + 1) % n).unwrap(), -1.));
            }
            Ok((
                SparseRowMat::try_new_from_triplets(n, n, &entries).unwrap(),
                native(n),
            ))
        },
        |(a, x)| {
            let mut y = vec![0.; n];
            let mut z = vec![0.; n];
            let input = MatRef::from_column_major_slice(x, n, 1);
            sparse_dense_matmul(
                MatMut::from_column_major_slice_mut(&mut y, n, 1),
                Accum::Replace,
                a.as_ref(),
                input,
                1.,
                par,
            );
            sparse_dense_matmul(
                MatMut::from_column_major_slice_mut(&mut z, n, 1),
                Accum::Replace,
                a.transpose(),
                input,
                1.,
                par,
            );
            Ok((y, z))
        },
        |_, (y, z), _| {
            assert_eq!(y, expected);
            assert_eq!(z, dual);
            Ok(())
        },
    )
}

#[cfg(feature = "cuda")]
pub fn cuda(t: &Trial, shape: &[usize], expected: &[f64], dual: &[f64]) -> Result<()> {
    use wishbone_cuda::{Csr, Engine, Format, InputId, Operator, Precision, SparseMode, devices};
    use zerocopy::IntoBytes;
    let n = shape[0];
    use crate::runner::Readback;
    let engine = std::cell::RefCell::new(
        Engine::new(0, devices().unwrap()[0].units * 7 / 10, 8 << 30).unwrap(),
    );
    let id = || InputId {
        generation: std::sync::Arc::new(()),
        region: [0; 4],
    };
    t.run(
        shape,
        || {
            Ok((
                Rows::new(n, false),
                native(n),
                Operator {
                    generation: id(),
                    format: Format {
                        component: Precision::F64,
                        complex: false,
                    },
                    rows: n,
                    columns: n,
                    nnz: 2 * n,
                },
                id(),
                std::array::from_fn(|_| {
                    Readback::<f64>::new(t.profile, &mut engine.borrow_mut(), n)
                }),
            ))
        },
        |(a, x, op, key, [left, right])| {
            let mut engine = engine.borrow_mut();
            let mut apply = |mode, buffer: &mut Readback| {
                let csr = (!engine.has_operator(op, mode)).then_some(Csr {
                    offsets: &a.offsets,
                    indices: &a.columns,
                    values: a.values.as_bytes(),
                });
                let mut out = Vec::new();
                engine
                    .spmv(
                        op.clone(),
                        csr,
                        mode,
                        x.as_bytes(),
                        buffer.target(&mut out),
                        Some(key.clone()),
                    )
                    .unwrap();
                out
            };
            Ok((
                apply(SparseMode::Direct, left),
                apply(SparseMode::Transpose, right),
            ))
        },
        |(_, _, _, _, [left, right]), (y, z), _| {
            assert_eq!(left.result(&y), expected);
            assert_eq!(right.result(&z), dual);
            Ok(())
        },
    )
}
