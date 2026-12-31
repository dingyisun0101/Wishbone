//! The SIMD prefix and scalar tail must follow the same component arithmetic.
use wishbone::{Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

#[test]
fn native_complex_entries_and_ordered_rows() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .bitwise(true)
        .collect(TRACE)
        .start()?;
    macro_rules! verify {
        ($dtype:ident) => {{
            let a = scalar!(Complex, $dtype, 0.1, -0.3)?;
            let b = scalar!(Complex, $dtype, 0.5, 1.25)?;
            let z = scalar!(Complex, $dtype, -0.0, 0.0)?;
            let c = scalar!(Complex, $dtype, 0.0, -1.0)?;
            let d = scalar!(Complex, $dtype, 0.5, -0.1)?;
            let data = [a, b, z, c, d];
            let n = 32_771;
            let right = [c, d, b, a, b];
            let tensor = |pattern: [Scalar<Complex, $dtype>; 5]| {
                Tensor::new(
                    [Axis::new(n, None, None)?],
                    Values(pattern.into_iter().cycle().take(n).collect::<Vec<_>>()),
                )
            };
            let x = tensor(data)?;
            let y = tensor(right)?;
            macro_rules! check {
                ($pair:ident, $scalar:ident, $simd:expr) => {{
                    let mut inplace = tensor(data)?;
                    let fresh = (&x)
                        .result_in(NEW_OBJ)
                        .$pair(&y, Pairing::ALIGNED)?
                        .finish();
                    assert_eq!(rt.statistics().events().last().unwrap().simd, $simd);
                    (&mut inplace)
                        .result_in(SAME_OBJ)
                        .$pair(&y, Pairing::ALIGNED)?
                        .finish();
                    assert_eq!(rt.statistics().events().last().unwrap().simd, $simd);
                    let reference = data
                        .iter()
                        .zip(right)
                        .map(|(a, b)| Ok(a.result_in(NEW_OBJ).$scalar(&b)?.finish()))
                        .collect::<Result<Vec<_>>>()?;
                    for (i, (u, v)) in fresh
                        .into_storage()
                        .0
                        .iter()
                        .zip(inplace.into_storage().0.iter())
                        .enumerate()
                    {
                        assert_eq!(u.as_bytes(), reference[i % 5].as_bytes());
                        assert_eq!(u.as_bytes(), v.as_bytes());
                    }
                }};
            }
            check!(componentwise_addition, scalar_addition, true);
            check!(componentwise_subtraction, scalar_subtraction, true);
            check!(componentwise_multiplication, scalar_multiplication, true);
            check!(componentwise_division, scalar_division, false);
            let fresh = (&x).result_in(NEW_OBJ).scalar_multiplication(&a)?.finish();
            let serial = rayon::ThreadPoolBuilder::new()
                .num_threads(1)
                .build()
                .unwrap();
            let policy = rt.statistics().config();
            rt.configure(policy.bitwise(false))?;
            let (product, scaled_once) = serial.install(|| -> Result<_> {
                Ok((
                    (&x).result_in(NEW_OBJ)
                        .componentwise_multiplication(&y, Pairing::ALIGNED)?
                        .finish(),
                    (&x).result_in(NEW_OBJ).scalar_multiplication(&a)?.finish(),
                ))
            })?;
            let paired = (&x)
                .result_in(NEW_OBJ)
                .componentwise_multiplication(&y, Pairing::ALIGNED)?
                .finish();
            let scaled_parallel = (&x).result_in(NEW_OBJ).scalar_multiplication(&a)?.finish();
            rt.configure(policy)?;
            for (left, right) in [(product, paired), (scaled_once, scaled_parallel)] {
                let left = left.into_storage().0;
                let right = right.into_storage().0;
                for (u, v) in left.iter().zip(right.iter()) {
                    assert_eq!(u.as_bytes(), v.as_bytes());
                }
            }
            let mut scaled = tensor(data)?;
            (&mut scaled)
                .result_in(SAME_OBJ)
                .scalar_multiplication(&a)?
                .finish();
            let reference = data
                .iter()
                .map(|x| Ok(x.result_in(NEW_OBJ).scalar_multiplication(&a)?.finish()))
                .collect::<Result<Vec<_>>>()?;
            for (i, (u, v)) in fresh
                .into_storage()
                .0
                .iter()
                .zip(scaled.into_storage().0.iter())
                .enumerate()
            {
                assert_eq!(u.as_bytes(), reference[i % 5].as_bytes());
                assert_eq!(u.as_bytes(), v.as_bytes());
            }
            // Each matrix row contains full SIMD groups and a scalar tail.
            let rows = Axis::new(397, None, None)?;
            let cols = Axis::new(19, None, None)?;
            let k = Axis::new(5, None, None)?;
            let lhs = Matrix::new(
                rows,
                k.clone(),
                Values(data.into_iter().cycle().take(397 * 5).collect::<Vec<_>>()),
                Property::GENERAL,
            )?;
            let rhs = Matrix::new(
                k,
                cols,
                Values(right.into_iter().cycle().take(5 * 19).collect::<Vec<_>>()),
                Property::GENERAL,
            )?;
            let mut expected = Vec::new();
            for j in 0..19 {
                let mut sum = scalar!(Complex, $dtype, 0.0, 0.0)?;
                for (i, x) in data.iter().enumerate() {
                    let term = x
                        .result_in(NEW_OBJ)
                        .scalar_multiplication(&right[(i * 19 + j) % 5])?
                        .finish();
                    (&mut sum)
                        .result_in(SAME_OBJ)
                        .scalar_addition(&term)?
                        .finish();
                }
                expected.push(sum);
            }
            for threads in [1, 4] {
                let pool = rayon::ThreadPoolBuilder::new()
                    .num_threads(threads)
                    .build()
                    .unwrap();
                let result = pool.install(|| -> Result<_> {
                    Ok((&lhs)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication(&rhs, Pairing::ALIGNED)?
                        .finish())
                })?;
                let event = rt.statistics().events().last().unwrap().clone();
                assert!(event.simd && !event.faer);
                assert_eq!(event.parallel, threads > 1);
                for (i, x) in result.into_tensor().into_storage().0.iter().enumerate() {
                    assert_eq!(x.as_bytes(), expected[i % 19].as_bytes());
                }
            }
        }};
    }
    verify!(F32);
    verify!(F64);
    // Which NaN payload survives arithmetic can depend on the order
    // of machine operands. An ordered request must keep that choice
    // when the number of workers changes.
    let pools = [1, 4].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    macro_rules! payloads {
        ($dtype:ident, $a:literal, $b:literal) => {{
            let a = scalar!(Complex,$dtype,bits $a,$b)?;
            let b = scalar!(Complex,$dtype,bits $b,$a)?;
            let unit = scalar!(Complex,$dtype,1.0,0.0)?;
            let n = 32_771;
            let vector = |data: [Scalar<Complex,$dtype>; 3]| {
                Tensor::new([Axis::new(n, None, None)?], Values(data.into_iter().cycle().take(n).collect::<Vec<_>>()))
            };
            let x = vector([a,b,unit])?;
            let y = vector([b,unit,a])?;
            let evaluate = |p: &rayon::ThreadPool| p.install(|| -> Result<_> {
                Ok([(&x).result_in(NEW_OBJ).componentwise_multiplication(&y, Pairing::ALIGNED)?.finish(), (&x).result_in(NEW_OBJ).scalar_multiplication(&b)?.finish()])
            });
            for (left,right) in evaluate(&pools[0])?.into_iter().zip(evaluate(&pools[1])?) {
                let left = left.into_storage().0;
                let right = right.into_storage().0;
                for (i,(u,v)) in left.iter().zip(right.iter()).enumerate() {
                    assert_eq!(u.as_bytes(),v.as_bytes(),"{} entry {i}", stringify!($dtype));
                }
            }
        }}
    }
    payloads!(F32, 0x7fc00011, 0xffc0002a);
    payloads!(F64, 0x7ff8000000000011, 0xfff800000000002a);
    Ok(())
}
