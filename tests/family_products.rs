//! Component order, matrix reuse and matrix choice must be independent of the team size.
use wishbone::prelude::*;

#[test]
fn shared_and_member_transforms() -> Result<()> {
    let rt = Runtime::DEFAULT.start()?;
    let members = 12_289;
    let member = Axis::new(members, None, None)?;
    let basis = [
        scalar!(Real, F32, -2.0)?,
        scalar!(Real, F32, 1.0)?,
        scalar!(Real, F32, 0.0)?,
        scalar!(Real, F32, 4.0)?,
    ];
    let pools = [1, 4].map(|n| {
        rayon::ThreadPoolBuilder::new()
            .num_threads(n)
            .build()
            .unwrap()
    });
    for (n, m) in [(2, 2), (3, 3), (4, 4), (3, 5)] {
        let x = Axis::new(n, None, None)?;
        let y = Axis::new(m, None, None)?;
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
        for bitwise in [false, true] {
            rt.configure(Runtime::DEFAULT.bitwise(bitwise))?;
            for pool in &pools {
                let (same, different) = pool.install(|| -> Result<_> {
                    Ok((
                        (&v).result_in(NEW_OBJ)
                            .apply_matrix(&shared, ALIGNED)?
                            .finish(),
                        (&v).result_in(NEW_OBJ)
                            .apply_matrix(&each, ALIGNED)?
                            .finish(),
                    ))
                })?;
                for (i, t) in [(0, &same), (1, &different)] {
                    for p in [0, 1, 127, 4095, 4096, members - 1] {
                        for r in 0..m {
                            let mut expected = scalar!(Real, F32, 0.0)?;
                            for j in 0..n {
                                let term = (&table[(i * p * m + r) * n + j])
                                    .result_in(NEW_OBJ)
                                    .multiply(&components[p * n + j])?
                                    .finish();
                                (&mut expected).result_in(SAME_OBJ).add(&term)?.finish();
                            }
                            assert_eq!(t.read(Address::flat(p * m + r + 1))?, expected);
                        }
                    }
                }
            }
        }
    }
    Ok(())
}
