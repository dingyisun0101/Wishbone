//! Dense transposes preserve bits, identities and complete member axes.
use wishbone::{Reason, Result, prelude::*, runtime::*};
use zerocopy::IntoBytes;

#[test]
fn transposes_preserve_logical_order_and_component_bits() -> Result<()> {
    let rt = Runtime::DEFAULT
        .log_from(NORMAL)
        .execute_on(CPU)
        .collect(TRACE)
        .bitwise(true)
        .start()?;
    let config = rt.statistics().config();
    let axis = |n, role| Axis::new(n, None, Some(role));
    let table = [
        scalar!(Complex,F32,bits 0x80000000,0)?,
        scalar!(Complex,F32,bits 0x7f800001,0xff800009)?,
        scalar!(Complex,F32,bits 1,0x80000000)?,
        scalar!(Complex,F32,bits 0x7fc00002,0x7fc000f0)?,
        scalar!(Complex, F32, 1.0, -2.0)?,
    ];
    for workers in [1, 4] {
        let pool = rayon::ThreadPoolBuilder::new()
            .num_threads(workers)
            .build()
            .unwrap();
        for (count, rows, cols) in [
            (1, 1024, 64),
            (2, 2049, 17),
            (3, 129, 131),
            (33, 13, 127),
            (5, 64, 129),
            (4, 1, 2),
        ] {
            let n = count * rows * cols;
            let value = |i: usize| table[(i * 13 + i / 7 + i / 29) % table.len()];
            let shape = [
                axis(count, "member")?,
                axis(rows, "row")?,
                axis(cols, "col")?,
            ];
            let [batch, r, c] = shape.clone();
            let x: Family<Matrix<Complex, F32>, 3> = Family::new(
                batch.clone(),
                [r.clone(), c.clone()],
                Values((0..n).map(value).collect::<Vec<_>>()),
            )?;
            for padding in [16, 0] {
                rt.configure(RuntimeConfig {
                    memory_budget: (2 * n + padding) * 8,
                    ..config
                })?;
                for mode in [Transpose::PLAIN, Transpose::CONJUGATE] {
                    let y = pool
                        .install(|| (&x).result_in(NEW_OBJ).transpose(mode).map(|z| z.finish()))?
                        .into_tensor();
                    assert_eq!(y.describe().axes, [batch.clone(), c.clone(), r.clone()]);
                    let (storage, _) = y.into_storage();
                    assert_eq!(storage.describe().length, n);
                    for (i, z) in storage.iter().enumerate() {
                        let (member, j) = (i / (rows * cols), i % (rows * cols));
                        let source = value((member * rows + j % rows) * cols + j / rows);
                        let mut expected: [u8; 8] = source.as_bytes().try_into().unwrap();
                        if mode == Transpose::CONJUGATE {
                            let im = u32::from_ne_bytes(expected[4..].try_into().unwrap());
                            expected[4..].copy_from_slice(&(im ^ 0x80000000).to_ne_bytes());
                        }
                        assert_eq!(z.as_bytes(), expected);
                    }
                }
            }
            rt.configure(config)?;
        }
    }
    let neg = scalar!(Complex, I8, 0, -128)?;
    let zero = scalar!(Complex, I8, 0, 0)?;
    let m = Matrix::new(
        axis(2, "row")?,
        axis(3, "col")?,
        Values([zero, zero, neg, zero, zero, zero]),
        Property::GENERAL,
    )?;
    let err = (&m)
        .result_in(NEW_OBJ)
        .transpose(Transpose::CONJUGATE)
        .unwrap_err();
    assert_eq!((err.coordinate, err.reason), (vec![1, 3], Reason::Overflow));
    assert_eq!(m.read_component(Flat(3))?, neg);
    Ok(())
}
