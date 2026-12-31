//! Dense products with other native floating-point formats. The integer
//! oracle and both native matrices are independent of Wishbone arithmetic.
use crate::runner::*;
use wishbone::{Result, prelude::*};
use zerocopy::IntoBytes;

// Keep both components small enough for every intermediate to be exactly
// representable. Change the imaginary component independently of the real.
pub(crate) fn oracle([m, k, n]: [usize; 3], complex: bool, count: usize) -> Vec<[i32; 2]> {
    let source = |i| {
        let [re, im] = [[-2, 1], [-1, -2], [0, 2], [1, 0], [2, -1]][key(i)];
        [re, if complex { im } else { 0 }]
    };
    let a = (0..count * m * k).map(source).collect::<Vec<_>>();
    let b = (0..count * k * n).map(source).collect::<Vec<_>>();
    let mut out = vec![[0, 0]; count * m * n];
    for (p, (row, source)) in out.chunks_exact_mut(n).zip(a.chunks_exact(k)).enumerate() {
        let b = &b[(p / m) * k * n..];
        for (&[a, b], rhs) in source.iter().zip(b.chunks_exact(n)) {
            for (z, &[c, d]) in row.iter_mut().zip(rhs) {
                z[0] += a * c - b * d;
                z[1] += a * d + b * c;
            }
        }
    }
    out
}

pub fn run(t: &Trial) -> Result<()> {
    let m = t.extent([5, 128, 384]);
    let (k, n) = (m + 1, m + 3);
    let shape = [m, k, n];
    let expected = oracle(shape, t.case != Case::DenseF32, 1);
    // Instantiate identical loops with the native scalar of each library.
    macro_rules! compare {
        ($domain:ident,$dtype:ident,$f:ty,$elem:ty,$make:expr,$table:expr) => {{
            let element = $make;
            let native = |len: usize| {
                let values = [
                    element(-2., 1.),
                    element(-1., -2.),
                    element(0., 2.),
                    element(1., 0.),
                    element(2., -1.),
                ];
                (0..len).map(|i| values[key(i)]).collect::<Vec<$elem>>()
            };
            let check = |data: &[$elem]| {
                assert_eq!(data.len(), m * n);
                for (&actual, &[re, im]) in data.iter().zip(&expected) {
                    assert_eq!(actual, element(re as $f, im as $f));
                }
            };
            let inputs = || Ok((native(m * k), native(k * n)));
            let zero = element(0., 0.);
            let one = element(1., 0.);
            if matches!(t.profile, Profile::Faer) {
                let workers = rayon::current_num_threads();
                let par = if workers > 1 {
                    faer::Par::rayon(workers)
                } else {
                    faer::Par::Seq
                };
                return t.run(
                    &shape,
                    inputs,
                    |(a, b)| {
                        let mut out = vec![zero; m * n];
                        faer::linalg::matmul::matmul(
                            faer::MatMut::from_row_major_slice_mut(&mut out, m, n),
                            faer::Accum::Replace,
                            faer::MatRef::from_row_major_slice(a, m, k),
                            faer::MatRef::from_row_major_slice(b, k, n),
                            one,
                            par,
                        );
                        Ok(out)
                    },
                    |_, z, _| {
                        check(&z);
                        Ok(())
                    },
                );
            }
            #[cfg(feature = "cuda")]
            if matches!(
                t.profile,
                Profile::CuBlas | Profile::CuBlasReuse | Profile::CuBlasPinned
            ) {
                return cuda::<$f, $elem, $elem>(
                    t,
                    &shape,
                    wishbone_cuda::Precision::$dtype,
                    inputs,
                    check,
                );
            }
            match t.backend {
                Backend::Rust => t.run(
                    &shape,
                    inputs,
                    |(a, b)| {
                        let mut c = vec![zero; m * n];
                        for (row, source) in c.chunks_exact_mut(n).zip(a.chunks_exact(k)) {
                            for (&x, rhs) in source.iter().zip(b.chunks_exact(n)) {
                                for (z, &y) in row.iter_mut().zip(rhs) {
                                    *z += x * y;
                                }
                            }
                        }
                        Ok(c)
                    },
                    |_, z, _| {
                        check(&z);
                        Ok(())
                    },
                ),
                Backend::Ndarray => t.run(
                    &shape,
                    || {
                        Ok((
                            ndarray::Array2::from_shape_vec((m, k), native(m * k)).unwrap(),
                            ndarray::Array2::from_shape_vec((k, n), native(k * n)).unwrap(),
                        ))
                    },
                    |(a, b)| Ok(a.dot(b)),
                    |_, z, _| {
                        check(z.as_slice().unwrap());
                        Ok(())
                    },
                ),
                Backend::Wishbone => {
                    let table: [Scalar<$domain, $dtype>; 5] = $table;
                    let matrix = |r, c| {
                        Matrix::new(
                            axis(r)?,
                            axis(c)?,
                            Values((0..r * c).map(|i| table[key(i)]).collect::<Vec<_>>()),
                            Property::GENERAL,
                        )
                    };
                    t.run(
                        &shape,
                        || Ok((matrix(m, k)?, matrix(k, n)?)),
                        |(a, b)| {
                            Ok((&*a)
                                .result_in(NEW_OBJ)
                                .matrix_multiplication(b, Pairing::ALIGNED)?
                                .finish())
                        },
                        |_, z, _| {
                            let (storage, _) = z.into_tensor().into_storage();
                            assert_eq!(storage.describe().length, m * n);
                            for (v, &[re, im]) in storage.iter().zip(&expected) {
                                let actual = bytemuck::pod_read_unaligned::<$elem>(v.as_bytes());
                                assert_eq!(actual, element(re as $f, im as $f));
                            }
                            Ok(())
                        },
                    )
                }
            }
        }};
    }
    macro_rules! complex {
        ($dtype:ident,$f:ty,$c:ty) => {{
            compare!(
                Complex,
                $dtype,
                $f,
                $c,
                <$c>::new,
                [
                    scalar!(Complex, $dtype, -2.0, 1.0)?,
                    scalar!(Complex, $dtype, -1.0, -2.0)?,
                    scalar!(Complex, $dtype, 0.0, 2.0)?,
                    scalar!(Complex, $dtype, 1.0, 0.0)?,
                    scalar!(Complex, $dtype, 2.0, -1.0)?,
                ]
            )
        }};
    }
    match t.case {
        Case::DenseF32 => compare!(
            Real,
            F32,
            f32,
            f32,
            |a: f32, _: f32| a,
            [
                scalar!(Real, F32, -2.0)?,
                scalar!(Real, F32, -1.0)?,
                scalar!(Real, F32, 0.0)?,
                scalar!(Real, F32, 1.0)?,
                scalar!(Real, F32, 2.0)?
            ]
        ),
        Case::ComplexF32 => complex!(F32, f32, faer::c32),
        Case::ComplexF64 => complex!(F64, f64, faer::c64),
        _ => unreachable!(),
    }
}

#[cfg(feature = "cuda")]
pub(crate) fn cuda<F, V, O: bytemuck::Pod>(
    t: &Trial,
    shape: &[usize],
    component: wishbone_cuda::Precision,
    inputs: impl Fn() -> Result<(Vec<V>, Vec<V>)>,
    check: impl Fn(&[O]),
) -> Result<()>
where
    F: bytemuck::Pod + zerocopy::FromBytes + IntoBytes + zerocopy::Immutable,
    V: bytemuck::Pod,
{
    use wishbone_cuda::{Engine, Format, InputId, Op, Plan, devices};
    let (batches, m, k, n) = match *shape {
        [m, k, n] => (1, m, k, n),
        [count, m, k, n] => (count, m, k, n),
        _ => unreachable!(),
    };
    let parts = size_of::<V>() / size_of::<F>();
    let plan = Plan {
        format: Format {
            component,
            complex: parts == 2,
        },
        op: match t.case {
            Case::ComplexDotF32 | Case::ComplexDotF64 => Op::InnerLeft,
            Case::ComplexNormF32 | Case::ComplexNormF64 => Op::Norm,
            _ => Op::Product,
        },
        rows: m,
        inner: k,
        cols: n,
        batches,
        library: true,
    };
    let reuse = matches!(t.profile, Profile::CuBlasReuse | Profile::CuBlasPinned);
    let engine = std::cell::RefCell::new(
        Engine::new(0, devices().unwrap()[0].units * 7 / 10, 8 << 30).unwrap(),
    );
    t.run(
        shape,
        || {
            let (a, b) = inputs()?;
            let keys = std::array::from_fn(|_| {
                reuse.then(|| InputId {
                    generation: std::sync::Arc::new(()),
                    region: [0; 4],
                })
            });
            let readback = Readback::<F>::new(
                t.profile,
                &mut engine.borrow_mut(),
                batches * m * n * (size_of::<O>() / size_of::<F>()),
            );
            Ok((a, b, keys, readback))
        },
        |(a, b, keys, readback)| {
            let mut output = Vec::new();
            let (used, _) = engine
                .borrow_mut()
                .run_cached(
                    plan,
                    bytemuck::cast_slice(a),
                    bytemuck::cast_slice(b),
                    readback.target(&mut output),
                    keys.clone(),
                )
                .unwrap();
            assert!(used);
            Ok(output)
        },
        |(_, _, _, readback), out, _| {
            check(bytemuck::cast_slice(readback.result(&out)));
            Ok(())
        },
    )
}
