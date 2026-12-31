//! A family can share matrices across one axis and reorder a second axis.
//! Matrix kernels must respect the same correspondence as scalar evaluation.
use wishbone::{Result, prelude::*, runtime::*};

#[test]
fn indexed_matrix_pairs() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .collect(TRACE)
        .start()?;
    let config = rt.statistics().config();
    let sites = IndexSet::new(["A", "B"])?;
    let site = Axis::new(2, Some((&sites, sites.members().to_vec())), Some("site"))?;
    let rev = Axis::new(
        2,
        Some((&sites, sites.members().iter().cloned().rev().collect())),
        Some("site"),
    )?;
    let time = Axis::new(5, None, Some("time"))?;
    macro_rules! verify {
        ($domain:ident,$dtype:ident,$zero:expr, $one:expr, $factor:expr) => {{
            let zero = $zero?;
            let one = $one?;
            let factor = $factor?;
            let square = (&factor)
                .result_in(NEW_OBJ)
                .scalar_multiplication(&factor)?
                .finish();
            for (rows, k, cols) in [
                (2, 2, 2),
                (3, 3, 3),
                (4, 4, 4),
                (7, 5, 9),
                (5, 9, 7),
                (3, 4, 1),
                (7, 11, 1),
                (16, 16, 1),
                (17, 19, 1),
            ] {
                let r = Axis::new(rows, None, None)?;
                let c = Axis::new(cols, None, None)?;
                let inner = Axis::new(k, None, None)?;
                let values = (0..10 * rows * k)
                    .map(|i| [one, factor, zero, one, factor][(i + i / 7) % 5])
                    .collect::<Vec<_>>();
                let x: Family<Matrix<$domain, $dtype>, 4> = Family::new(
                    [time.clone(), site.clone()],
                    [r, inner.clone()],
                    Values(values.clone()),
                )?;
                let rhs = (0..2 * k * cols)
                    .map(|i| {
                        if i % cols == i / cols % k {
                            if i < k * cols { factor } else { one }
                        } else {
                            zero
                        }
                    })
                    .collect::<Vec<_>>();
                let y: Family<Matrix<$domain, $dtype>, 3> =
                    Family::new(rev.clone(), [inner, c], Values(rhs))?;
                for bitwise in [false, true] {
                    rt.configure(config.bitwise(bitwise))?;
                    let z: Family<Matrix<$domain, $dtype>, 4> = (&x)
                        .result_in(NEW_OBJ)
                        .matrix_multiplication(&y, Pairing::ALIGNED)?
                        .finish();
                    let event = rt.statistics().events().last().unwrap().clone();
                    assert_eq!(event.faer, !bitwise && rows > 4 && (cols > 1 || k > 12));
                    assert_eq!(z.describe().axes[..2], [time.clone(), site.clone()]);
                    for (i, v) in z.into_tensor().into_storage().0.iter().enumerate() {
                        let j = i % cols;
                        let a = if j < k {
                            values[(i / cols) * k + j]
                        } else {
                            zero
                        };
                        let expected = if (i / cols / rows) % 2 == 0 || a == zero {
                            a
                        } else if a == one {
                            factor
                        } else {
                            square
                        };
                        assert_eq!(v, expected, "shape {rows}x{k}x{cols}, position {i}");
                    }
                }
            }
        }};
    }
    verify!(
        Real,
        F32,
        scalar!(Real, F32, 0.0),
        scalar!(Real, F32, 1.0),
        scalar!(Real, F32, -2.0)
    );
    verify!(
        Real,
        F64,
        scalar!(Real, F64, 0.0),
        scalar!(Real, F64, 1.0),
        scalar!(Real, F64, -2.0)
    );
    verify!(
        Complex,
        F32,
        scalar!(Complex, F32, 0.0, 0.0),
        scalar!(Complex, F32, 1.0, 0.0),
        scalar!(Complex, F32, -1.0, 2.0)
    );
    verify!(
        Complex,
        F64,
        scalar!(Complex, F64, 0.0, 0.0),
        scalar!(Complex, F64, 1.0, 0.0),
        scalar!(Complex, F64, -1.0, 2.0)
    );
    Ok(())
}
