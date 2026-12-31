//! Infallible addition and subtraction after leading-axis alignment.
//! Distribute whole rows, preserving the component order within each row.
use crate::{DType, Domain, Result, Scalar, dtype::Op};
use zerocopy::{FromBytes, IntoBytes};

/// A reversed row order has two regular streams. Keep the inner width
/// constant so the compiler can unroll the component operations.
pub(crate) fn update_rows<D: Domain, T: DType>(
    values: &mut [Scalar<D, T>],
    right: &[Scalar<D, T>],
    map: &[usize],
    reversed: bool,
    op: Op,
) -> Result<()> {
    debug_assert!(matches!(op, Op::Add | Op::Subtract) && T::NATIVE_FLOAT);
    let width = values.len() / map.len();
    if D::COUNT == 1 && reversed && (1..=4).contains(&width) {
        macro_rules! reversed_rows {
            ($f:ty) => {{
                let dst = <[$f]>::mut_from_bytes(values.as_mut_bytes()).unwrap();
                let rhs = <[$f]>::ref_from_bytes(right.as_bytes()).unwrap();
                macro_rules! rows {
                    ($n:literal) => {{
                        let dst = dst.as_chunks_mut::<$n>().0;
                        let rhs = rhs.as_chunks::<$n>().0;
                        super::stream::tiles(
                            dst,
                            false,
                            super::GRAIN / $n,
                            $n,
                            64,
                            |start, part| {
                                let end = rhs.len() - start;
                                let src = &rhs[end - part.len()..end];
                                for (x, y) in part.iter_mut().zip(src.iter().rev()) {
                                    for j in 0..$n {
                                        x[j] = if matches!(op, Op::Add) {
                                            x[j] + y[j]
                                        } else {
                                            x[j] - y[j]
                                        };
                                    }
                                }
                            },
                        )
                    }};
                }
                return match width {
                    1 => rows!(1),
                    2 => rows!(2),
                    3 => rows!(3),
                    4 => rows!(4),
                    _ => unreachable!(),
                };
            }};
        }
        match T::NAME {
            "F64" => reversed_rows!(f64),
            "F32" => reversed_rows!(f32),
            _ => {}
        }
    }

    let grain = (crate::cpu::GRAIN / width).max(1) * width;
    crate::cpu::blocks(values, grain, 1, |start, chunk| {
        if width == 3 {
            let rows = chunk.as_chunks_mut::<3>().0;
            let indices = &map[start / 3..start / 3 + rows.len()];
            let source = right.as_chunks::<3>().0;
            for (row, &index) in rows.iter_mut().zip(indices) {
                let other = source[index];
                for j in 0..3 {
                    row[j] = row[j]
                        .binary(op, other[j])
                        .expect("infallible floating-point kernel");
                }
            }
            return Ok(());
        }
        for (m, row) in chunk.chunks_exact_mut(width).enumerate() {
            let base = map[start / width + m] * width;
            let other = &right[base..base + width];
            for (x, &y) in row.iter_mut().zip(other) {
                *x = x.binary(op, y).expect("infallible floating-point kernel");
            }
        }
        Ok(())
    })
}
