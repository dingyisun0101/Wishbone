//! Dense operations preflight fallible arithmetic before the first write.
use super::{GRAIN, blocks, stream};
use crate::{DType, Domain, Result, Scalar, dtype::Op, runtime, storage::buffer};

fn validate_dense<D: Domain, T: DType>(
    x: &[Scalar<D, T>],
    y: &[Scalar<D, T>],
    op: Op,
    locate: &impl Fn(usize, crate::Error) -> crate::Error,
) -> Result<()> {
    if x.is_empty() || !T::NATIVE_FLOAT {
        return Ok(());
    }
    match op {
        Op::Add | Op::Subtract => return Ok(()),
        Op::Divide if y.len() == 1 => {
            return x[0].check_binary(op, &y[0]).map_err(|e| locate(0, e));
        }
        Op::Multiply if D::COUNT == 1 && y.len() == 1 && y[0].finite() && !y[0].is_zero_value() => {
            return Ok(());
        }
        _ => {}
    }
    for (i, a) in x.iter().enumerate() {
        a.check_binary(op, &y[if y.len() == 1 { 0 } else { i }])
            .map_err(|e| locate(i, e))?;
    }
    Ok(())
}

pub(crate) fn dense_output<D: Domain, T: DType>(
    left: &[Scalar<D, T>],
    right: &[Scalar<D, T>],
    op: Op,
    locate: impl Fn(usize, crate::Error) -> crate::Error + Sync,
) -> Result<crate::memory::Allocation<Scalar<D, T>>> {
    debug_assert!(right.len() == 1 || left.len() == right.len());
    validate_dense(left, right, op, &locate)?;
    let lanes = if T::NATIVE_FLOAT {
        32 / size_of::<T::Word>()
    } else {
        1
    };
    crate::memory::Allocation::grouped(left.len(), lanes, |simd| {
        if simd && let Some(mut out) = T::fresh(left, right, op)? {
            for i in out.len()..left.len() {
                out.push(
                    left[i]
                        .binary(op, if right.len() == 1 { right[0] } else { right[i] })
                        .map_err(|e| locate(i, e))?,
                );
            }
            return Ok(out);
        }
        let mut out = buffer(left.len())?;
        out.extend_from_slice(left);
        dense_validated(&mut out, right, op, locate, false)?;
        Ok(out)
    })
}

/// The right input is a scalar or a dense slice in matching logical order.
/// Fallible operations identify the exact entry before returning the error.
pub(crate) fn dense<D: Domain, T: DType>(
    owner: &runtime::Owner,
    dst: &mut [Scalar<D, T>],
    rhs: &[Scalar<D, T>],
    op: Op,
    locate: impl Fn(usize, crate::Error) -> crate::Error + Sync,
) -> Result<()> {
    validate_dense(dst, rhs, op, &locate)?;
    if !runtime::observing() || !(32768..=262144).contains(&dst.len()) {
        return dense_validated(dst, rhs, op, locate, false);
    }
    let key = runtime::exploration::Key {
        dtype: T::NAME,
        operation: op.name(),
        components: D::COUNT,
        entries: dst.len(),
        scalar: rhs.len() == 1,
        threads: crate::Runtime::active()?.cpu_threads(),
    };
    runtime::exploration::execute(owner, key, |serial| {
        dense_validated(dst, rhs, op, locate, serial)
    })
}

fn dense_validated<D: Domain, T: DType>(
    dst: &mut [Scalar<D, T>],
    rhs: &[Scalar<D, T>],
    op: Op,
    locate: impl Fn(usize, crate::Error) -> crate::Error + Sync,
    serial: bool,
) -> Result<()> {
    debug_assert!(rhs.len() == 1 || dst.len() == rhs.len());
    if !serial
        && D::COUNT == 1
        && T::NATIVE_FLOAT
        && stream::eligible(dst)
        && ((rhs.len() == 1 && matches!(op, Op::Multiply))
            || (dst.len() == rhs.len() && matches!(op, Op::Add | Op::Subtract)))
    {
        // Every pair has passed validate_dense. Whole packets and the
        // final tail follow the same arithmetic as the ordered path.
        return stream::sweep(dst, true, |start, x| {
            let uniform = rhs.len() == 1;
            let y = if uniform {
                rhs
            } else {
                &rhs[start..start + x.len()]
            };
            let done = T::vector(x, y, op, None);
            for (i, a) in x[done..].iter_mut().enumerate() {
                *a = a
                    .binary(op, y[if uniform { 0 } else { done + i }])
                    .expect("validated real operation");
            }
        });
    }
    let grain = if serial { dst.len() } else { GRAIN };
    blocks(dst, grain, 1, |start, x| {
        let y = if rhs.len() == 1 {
            rhs
        } else {
            &rhs[start..start + x.len()]
        };
        let done = T::vector(x, y, op, None);
        if done != 0 {
            runtime::used_simd();
        }
        for (i, a) in x.iter_mut().enumerate().skip(done) {
            *a = a
                .binary(op, if y.len() == 1 { y[0] } else { y[i] })
                .map_err(|e| locate(start + i, e))?;
        }
        Ok(())
    })
}
