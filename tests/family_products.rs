//! Component order, matrix reuse and matrix choice must be independent of the team size.
use wishbone::{Result, prelude::*, runtime::CPU};

#[test]
fn shared_and_member_transforms() -> Result<()> {
    let rt = Runtime::DEFAULT.start()?;
    let members = 32_771;
    let member = Axis::new(members, None);
    let basis = [
        scalar!(Real, F32, -2.0),
        scalar!(Real, F32, 1.0),
        scalar!(Real, F32, 0.0),
        scalar!(Real, F32, 4.0),
    ];
    let pools = [1, 4].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    for (n, m) in [(2, 2), (3, 3), (4, 4), (3, 5)] {
        let x = Axis::new(n, None);
        let y = Axis::new(m, None);
        let components: Vec<_> = basis.iter().copied().cycle().take(members * n).collect();
        let v: Family<Vector<Real, F32>> =
            Family::new(member.clone(), x.clone(), Values(components.clone()))?;
        let table: Vec<_> = (0..members * m * n)
            .map(|i| basis[(i + i / 7) % basis.len()])
            .collect();
        let shared = Matrix::new(
            y.clone(),
            x.clone(),
            Values(table[..m * n].to_vec()),
            Property::GENERAL,
        )?;
        let each: Family<Matrix<Real, F32>, 3> =
            Family::new(member.clone(), [y, x], Values(table.clone()))?;
        let other: Family<Vector<Real, F32>> = Family::new(
            member.clone(),
            Axis::new(n, None),
            Values(table[..members * n].to_vec()),
        )?;
        for bitwise in [false, true] {
            rt.configure(Runtime::DEFAULT.bitwise(bitwise))?;
            for pool in &pools {
                let (same, different, reverse, dots, cross) = pool.install(|| -> Result<_> {
                    Ok((
                        (&v).result_in(NEW_OBJ)
                            .matrix_vector_product(&shared, Pairing::ALIGNED)?
                            .finish(),
                        (&v).result_in(NEW_OBJ)
                            .matrix_vector_product(&each, Pairing::ALIGNED)?
                            .finish(),
                        (&each)
                            .result_in(NEW_OBJ)
                            .matrix_multiplication::<_, 2, 2>(&v, Pairing::ALIGNED)?
                            .finish(),
                        (&v).result_in(NEW_OBJ)
                            .inner_product::<_, 1>(
                                &other,
                                Pairing::ALIGNED,
                                InnerProduct::EUCLIDEAN,
                            )?
                            .finish(),
                        if n == 3 {
                            Some(
                                (&v).result_in(NEW_OBJ)
                                    .cross_product(&other, Pairing::ALIGNED)?
                                    .finish(),
                            )
                        } else {
                            None
                        },
                    ))
                })?;
                for p in [0, 1, 127, 4095, 4096, members - 1] {
                    let term = |i: usize, j: usize| -> Result<Scalar<Real, F32>> {
                        Ok((&components[p * n + i])
                            .result_in(NEW_OBJ)
                            .scalar_multiplication(&table[p * n + j])?
                            .finish())
                    };
                    let mut sum = scalar!(Real, F32, 0.0);
                    for j in 0..n {
                        (&mut sum)
                            .result_in(SAME_OBJ)
                            .scalar_addition(&term(j, j)?)?
                            .finish();
                    }
                    assert_eq!(dots.read_component(Flat(p + 1))?, sum);
                    if let Some(t) = &cross {
                        for i in 0..3 {
                            let (j, k) = ((i + 1) % 3, (i + 2) % 3);
                            let element = (&term(j, k)?)
                                .result_in(NEW_OBJ)
                                .scalar_subtraction(&term(k, j)?)?
                                .finish();
                            assert_eq!(t.read_component(Canonical([p + 1, i + 1]))?, element);
                        }
                    }
                }
                for (i, t) in [(0, &same), (1, &different), (1, &reverse)] {
                    for p in [0, 1, 127, 4095, 4096, members - 1] {
                        for r in 0..m {
                            let mut expected = scalar!(Real, F32, 0.0);
                            for j in 0..n {
                                let term = (&table[(i * p * m + r) * n + j])
                                    .result_in(NEW_OBJ)
                                    .scalar_multiplication(&components[p * n + j])?
                                    .finish();
                                (&mut expected)
                                    .result_in(SAME_OBJ)
                                    .scalar_addition(&term)?
                                    .finish();
                            }
                            assert_eq!(t.read_component(Flat(p * m + r + 1))?, expected);
                        }
                    }
                }
            }
        }
    }
    check_recycled_products(rt)
}

/// Drop a nonzero product before the next equal-sized output. The CPU
/// library must replace the old entries and ordered accumulation must
/// start at zero. A still-live result must keep its own values.
fn check_recycled_products(rt: &wishbone::runtime::RuntimeOwner) -> Result<()> {
    type Matrices = Family<Matrix<Real, F64>, 3>;
    let matrices = |rows, cols, x| -> Result<Matrices> {
        Family::new(
            Axis::new(3, None),
            [Axis::new(rows, None), Axis::new(cols, None)],
            Values(vec![scalar!(Real, F64, x); 3 * rows * cols]),
        )
    };
    let left = matrices(7, 9, 1.0_f64)?;
    let multiply = |factor| -> Result<Matrices> {
        let right = matrices(9, 5, factor)?;
        Ok((&left)
            .result_in(NEW_OBJ)
            .execute_on(CPU)
            .matrix_multiplication::<_, 3, 3>(&right, Pairing::ALIGNED)?
            .finish())
    };
    let held = multiply(3.)?.into_tensor();
    for bitwise in [false, true, false] {
        rt.configure(Runtime::DEFAULT.bitwise(bitwise))?;
        for factor in [2., -1., 0.] {
            let next = multiply(factor)?.into_tensor();
            for i in 1..=105 {
                assert_eq!(
                    next.read_component(Flat(i))?,
                    scalar!(Real, F64, 9. * factor)
                );
                assert_eq!(held.read_component(Flat(i))?, scalar!(Real, F64, 27.));
            }
        }
    }
    Ok(())
}
