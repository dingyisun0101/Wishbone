//! Hermitian vector products. Check both components against an integer
//! sum outside each timed region. The conjugation is on the left.
use crate::runner::*;
use rayon::prelude::*;
use wishbone::{Result, prelude::*};
use zerocopy::IntoBytes;

pub fn run(t: &Trial) -> Result<()> {
    let n = t.extent([19, 65539, 1_048_579]);
    let shape = [1, n, 1];
    let index = |side: usize, i: usize| if side == 0 { key(i) } else { key(i * 7 + 3) };
    let components = [[-2i32, 1], [-1, -2], [0, 2], [1, 0], [2, -1]];
    let mut re = 0;
    let mut im = 0;
    for i in 0..n {
        let [a, b] = components[index(0, i)];
        let [c, d] = components[index(1, i)];
        re += a * c + b * d;
        im += a * d - b * c;
    }
    assert_ne!(im, 0);
    macro_rules! compare {
        ($dtype:ident,$f:ty,$z:ty) => {{
            type Z = $z;
            let target = Z::new(re as $f, im as $f);
            let raw = |side| {
                (0..n)
                    .map(|i| {
                        let [r, j] = components[index(side, i)];
                        Z::new(r as $f, j as $f)
                    })
                    .collect::<Vec<_>>()
            };
            let inputs = || Ok((raw(0), raw(1)));
            if matches!(t.profile, Profile::Faer) {
                let dot = |x: &[Z], y: &[Z]| {
                    faer::linalg::matmul::dot::inner_prod(
                        faer::RowRef::from_slice(x),
                        faer::Conj::Yes,
                        faer::ColRef::from_slice(y),
                        faer::Conj::No,
                    )
                };
                return t.run(
                    &shape,
                    inputs,
                    |(x, y)| {
                        Ok(if rayon::current_num_threads() == 1 {
                            dot(x, y)
                        } else {
                            x.par_chunks(4096)
                                .zip(y.par_chunks(4096))
                                .map(|(u, v)| dot(u, v))
                                .sum()
                        })
                    },
                    |_, z, _| {
                        assert_eq!(z, target);
                        Ok(())
                    },
                );
            }
            #[cfg(feature = "cuda")]
            if matches!(
                t.profile,
                Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
            ) {
                return crate::formats::cuda::<$f, Z, Z>(
                    t,
                    &shape,
                    wishbone_cuda::Precision::$dtype,
                    inputs,
                    |z| assert_eq!(z, &[target]),
                );
            }
            match t.backend {
                Backend::Rust => t.run(
                    &shape,
                    inputs,
                    |(x, y)| {
                        let term = |i: usize| x[i].conj() * y[i];
                        Ok(if rayon::current_num_threads() == 1 {
                            (0..n).map(term).sum::<Z>()
                        } else {
                            (0..n).into_par_iter().with_min_len(4096).map(term).sum()
                        })
                    },
                    |_, z, _| {
                        assert_eq!(z, target);
                        Ok(())
                    },
                ),
                Backend::Ndarray => t.run(
                    &shape,
                    || Ok((ndarray::Array1::from(raw(0)), ndarray::Array1::from(raw(1)))),
                    |(x, y)| {
                        Ok(ndarray::Zip::from(&*x)
                            .and(&*y)
                            .fold(Z::default(), |s, &a, &b| s + a.conj() * b))
                    },
                    |_, z, _| {
                        assert_eq!(z, target);
                        Ok(())
                    },
                ),
                Backend::Wishbone => {
                    let table = [
                        scalar!(Complex, $dtype, -2.0, 1.0)?,
                        scalar!(Complex, $dtype, -1.0, -2.0)?,
                        scalar!(Complex, $dtype, 0.0, 2.0)?,
                        scalar!(Complex, $dtype, 1.0, 0.0)?,
                        scalar!(Complex, $dtype, 2.0, -1.0)?,
                    ];
                    let vector = |side| {
                        Vector::new(
                            axis(n)?,
                            Values((0..n).map(|i| table[index(side, i)]).collect::<Vec<_>>()),
                        )
                    };
                    t.run(
                        &shape,
                        || Ok((vector(0)?, vector(1)?)),
                        |(x, y)| {
                            Ok((&*x)
                                .result_in(NEW_OBJ)
                                .inner_product(y, Pairing::ALIGNED, InnerProduct::LEFT)?
                                .finish())
                        },
                        |_, z, _| {
                            assert_eq!(z.as_bytes(), bytemuck::bytes_of(&target));
                            Ok(())
                        },
                    )
                }
            }
        }};
    }
    if t.case == Case::ComplexDotF32 {
        compare!(F32, f32, faer::c32)
    } else {
        compare!(F64, f64, faer::c64)
    }
}
