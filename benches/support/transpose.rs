//! Physical transposes. Every implementation materializes an owned,
//! row-major result. Complex adjoints check the sign bit of zero as well.
use crate::runner::*;
use rayon::prelude::*;
use wishbone::{Result, prelude::*};
use zerocopy::IntoBytes;

pub fn run(t: &Trial) -> Result<()> {
    let rows = t.extent([5, 129, 1025]);
    let cols = match t.size {
        Size::Matrix(_, cols) => cols,
        _ => rows + 2,
    };
    let shape = [rows, cols];
    let n = rows * cols;
    let order = |i: usize| i % rows * cols + i / rows;
    macro_rules! compare {
        ($native:ty,$mode:expr,$table:expr,$scalars:expr,$change:expr) => {{
            let table: [$native; 5] = $table;
            let change = $change;
            let raw = || (0..n).map(|i| table[key(i)]).collect::<Vec<_>>();
            let expected = (0..n)
                .map(|i| change(table[key(order(i))]))
                .collect::<Vec<_>>();
            let check = |z: &[$native]| {
                assert_eq!(z.len(), n);
                assert!(
                    bytemuck::cast_slice::<_, u8>(z) == bytemuck::cast_slice::<_, u8>(&expected)
                );
                Ok(())
            };
            if matches!(t.profile, Profile::Transpose) {
                return t.run(
                    &shape,
                    || Ok(raw()),
                    |x| {
                        let mut out = vec![<$native>::default(); n];
                        transpose::transpose(x, &mut out, cols, rows);
                        if t.case == Case::Adjoint {
                            for z in &mut out {
                                *z = change(*z);
                            }
                        }
                        Ok(out)
                    },
                    |_, z, _| check(&z),
                );
            }
            match t.backend {
                Backend::Rust => t.run(
                    &shape,
                    || Ok(raw()),
                    |x| {
                        let get = |i| change(x[order(i)]);
                        Ok(if rayon::current_num_threads() == 1 {
                            (0..n).map(get).collect::<Vec<_>>()
                        } else {
                            (0..n).into_par_iter().with_min_len(1024).map(get).collect()
                        })
                    },
                    |_, z, _| check(&z),
                ),
                Backend::Ndarray => t.run(
                    &shape,
                    || Ok(ndarray::Array2::from_shape_vec((rows, cols), raw()).unwrap()),
                    |x| {
                        let mut out = ndarray::Array2::default((cols, rows));
                        ndarray::Zip::from(&mut out)
                            .and(x.t())
                            .for_each(|dst, &v| *dst = change(v));
                        Ok(out)
                    },
                    |_, z, _| check(z.as_slice().unwrap()),
                ),
                Backend::Wishbone => {
                    let scalars = $scalars;
                    t.run(
                        &shape,
                        || {
                            let values = (0..n).map(|i| scalars[key(i)]).collect::<Vec<_>>();
                            Matrix::new(axis(rows)?, axis(cols)?, Values(values), Property::GENERAL)
                        },
                        |x| Ok((&*x).result_in(NEW_OBJ).transpose($mode)?.finish()),
                        |_, out, _| {
                            let (storage, _) = out.into_tensor().into_storage();
                            assert_eq!(storage.describe().length, n);
                            for (got, target) in storage.iter().zip(&expected) {
                                assert_eq!(got.as_bytes(), bytemuck::bytes_of(target));
                            }
                            Ok(())
                        },
                    )
                }
            }
        }};
    }
    if t.case == Case::Transpose {
        compare!(
            f64,
            Transpose::PLAIN,
            [-2., -1., 0., 1., 2.],
            [
                scalar!(Real, F64, -2.0)?,
                scalar!(Real, F64, -1.0)?,
                scalar!(Real, F64, 0.0)?,
                scalar!(Real, F64, 1.0)?,
                scalar!(Real, F64, 2.0)?
            ],
            |x: f64| x
        )
    } else {
        type C = faer::c32;
        compare!(
            C,
            Transpose::CONJUGATE,
            [
                C::new(-2., 1.),
                C::new(-1., -2.),
                C::new(0., 2.),
                C::new(1., 0.),
                C::new(2., -1.)
            ],
            [
                scalar!(Complex, F32, -2.0, 1.0)?,
                scalar!(Complex, F32, -1.0, -2.0)?,
                scalar!(Complex, F32, 0.0, 2.0)?,
                scalar!(Complex, F32, 1.0, 0.0)?,
                scalar!(Complex, F32, 2.0, -1.0)?
            ],
            |x: C| C::new(x.re, -x.im)
        )
    }
}
