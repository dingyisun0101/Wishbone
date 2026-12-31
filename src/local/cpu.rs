mod packets;
use super::{Boundary, Program, Step};
use crate::{
    DType, Domain, Result, Scalar, View,
    cpu::{GRAIN, blocks},
    dtype::Op,
    index::coords,
    runtime,
};
use zerocopy::{FromBytes, IntoBytes};

// Infallible, pointwise formulas on a unique dense allocation need no
// destination buffer. No writable access is taken until the pattern matches.
pub(super) fn map_in_place<D: Domain, T: DType, const N: usize>(
    p: &Program<D, T, N>,
    data: &mut crate::memory::Allocation<Scalar<D, T>>,
) -> Result<bool> {
    use Step::*;
    if D::COUNT != 1 || !matches!(T::NAME, "F64" | "F32") {
        return Ok(false);
    }
    let [
        Sample(_),
        Constant(k),
        Binary(Op::Multiply),
        Constant(b),
        Binary(Op::Add),
    ] = p.code.as_slice()
    else {
        return Ok(false);
    };
    if !k.finite() || k.is_zero_value() {
        return Ok(false);
    }
    macro_rules! affine {
        ($float:ty,$lanes:literal,$packet:ty) => {{
            let k = <$float>::read_from_bytes(k.as_bytes()).unwrap();
            let b = <$float>::read_from_bytes(b.as_bytes()).unwrap();
            let y = <[$float]>::mut_from_bytes(data.as_mut_bytes()).unwrap();
            let apply = |_: usize, slice: &mut [$float]| {
                let (packets, tail) = slice.as_chunks_mut::<$lanes>();
                if !packets.is_empty() {
                    let k = <$packet>::splat(k);
                    let b = <$packet>::splat(b);
                    for dest in packets {
                        *dest = (<$packet>::from(*dest) * k + b).to_array();
                    }
                }
                for v in tail {
                    *v = *v * k + b;
                }
            };
            // A single in-cache sweep can cost less than a worker handoff.
            let simd = y.len() >= $lanes;
            if size_of_val(y) <= 256 << 10 {
                if simd {
                    runtime::used_simd();
                }
                apply(0, y);
            } else {
                crate::cpu::stream::sweep(y, simd, apply)?;
            }
        }};
    }
    match T::NAME {
        "F64" => affine!(f64, 4, wide::f64x4),
        "F32" => affine!(f32, 8, wide::f32x8),
        _ => unreachable!(),
    }
    Ok(true)
}

pub(super) fn evaluate<D: Domain, T: DType, const N: usize>(
    v: &View<'_, D, T, N>,
    p: &Program<D, T, N>,
    out: &mut [Scalar<D, T>],
) -> Result<()> {
    // Only multiply by a finite nonzero literal on unchecked packet paths.
    // All other products and divisions use the checked expression evaluator.
    let checked=p.code.iter().enumerate().any(|(i, step)|match step {
        Step::Binary(Op::Divide) | Step::Function(_)=>true,
        Step::Binary(Op::Multiply)=>!matches!(p.code.get(i.wrapping_sub(1)),Some(Step::Constant(k)) if k.finite() && !k.is_zero_value()),
        _=>false
    });
    if !checked
        && D::COUNT == 1
        && let Some(input) = v.dense()
    {
        macro_rules! native {
            ($float:ty,$eval:ident) => {
                if let (Ok(x), Ok(y)) = (
                    <[$float]>::ref_from_bytes(input.as_bytes()),
                    <[$float]>::mut_from_bytes(out.as_mut_bytes()),
                ) && $eval(x, y, p)?
                {
                    return Ok(());
                }
            };
        }
        match T::NAME {
            "F64" => {
                native!(f64, double);
            }
            "F32" => {
                native!(f32, single);
            }
            _ => {}
        }
    }
    let (mut depth, mut peak) = (0usize, 0);
    for step in &p.code {
        match step {
            Step::Sample(_) | Step::Constant(_) => depth += 1,
            Step::Binary(_) => depth -= 1,
            Step::Function(f) => depth -= f.arity() - 1,
            _ => {}
        }
        peak = peak.max(depth);
    }
    debug_assert_eq!(depth, 1);
    let axes = &v.plan.axes;
    let vector = if !checked && peak <= 8 && D::COUNT == 1 && matches!(T::NAME, "F64" | "F32") {
        v.dense()
            .and_then(|src| packets::strides(p, axes).map(|strides| (src, strides)))
    } else {
        None
    };
    blocks(out, GRAIN, p.code.len(), |start, chunk| {
        let mut stack = vec![Scalar::zero(); peak];
        let mut j = 0;
        while j < chunk.len() {
            let i = start + j;
            let c = coords(axes, i);
            if let Some((input, strides)) = &vector {
                let n = packets::interior(p, axes, &c, chunk.len() - j);
                if n >= 256 / size_of::<Scalar<D, T>>() {
                    let dest = &mut chunk[j..j + n];
                    let done = if T::NAME == "F64" {
                        packets::double(input, dest, i, p, strides)
                    } else {
                        packets::single(input, dest, i, p, strides)
                    };
                    if done > 0 {
                        j += done;
                        continue;
                    }
                }
            }
            let dest = &mut chunk[j];
            j += 1;
            if (0..N).any(|d| {
                p.boundary[d] == Boundary::PRESERVE
                    && (c[d] <= p.before[d] || axes[d].len - c[d] < p.after[d])
            }) {
                *dest = v.get(i);
                continue;
            }
            let locate = |mut e: crate::Error| {
                e.owner_coordinate = v.plan.owner_coordinate(v.plan.resolve(i));
                e.at(c.to_vec())
            };
            let mut top = 0;
            for &step in &p.code {
                match step {
                    Step::Sample(delta) => {
                        let mut j = 0;
                        let mut valid = true;
                        for d in 0..N {
                            let n = axes[d].len;
                            let a = (c[d] - 1) as i128 + delta[d] as i128;
                            let Some(k) = p.boundary[d].position(a, n) else {
                                valid = false;
                                break;
                            };
                            j = j * n + k;
                        }
                        stack[top] = if valid { v.get(j) } else { Scalar::zero() };
                        top += 1;
                    }
                    Step::Constant(k) => {
                        stack[top] = k;
                        top += 1;
                    }
                    Step::Binary(op) => {
                        top -= 1;
                        stack[top - 1] = stack[top - 1].binary(op, stack[top]).map_err(locate)?;
                    }
                    Step::Function(f) => {
                        let start = top - f.arity();
                        stack[start] = f.evaluate(&stack[start..top]).map_err(locate)?;
                        top = start + 1;
                    }
                    Step::Negate => stack[top - 1] = stack[top - 1].negated().map_err(locate)?,
                    Step::Conjugate => {
                        stack[top - 1] = stack[top - 1].conjugate().map_err(locate)?
                    }
                }
            }
            *dest = stack[0];
        }
        Ok(())
    })
}

// Lower common affine, quadratic and two-sample formulas once per call.
// Each path preserves all intermediate roundings, including the position
// of multiplication relative to addition. Edge handling stays outside SIMD.
macro_rules! native_formulas {
    ($name:ident, $float:ty, $lanes:literal, $packet:ty) => {
        fn $name<D: Domain, T: DType, const N: usize>(
            x: &[$float],
            y: &mut [$float],
            p: &Program<D, T, N>,
        ) -> Result<bool> {
            use Step::*;
            let constant = |k: &Scalar<D, T>| <$float>::read_from_bytes(k.as_bytes()).unwrap();
            let center = |a: &[isize; N]| *a == [0; N];
            let n = x.len();
            let (left, right) = if p.before == [0; N] && p.after == [0; N] {
                (0, 0)
            } else if N == 1 && p.boundary[0] == Boundary::PRESERVE {
                (p.before[0], p.after[0])
            } else {
                return Ok(false);
            };
            if left.saturating_add(right) >= n {
                y.copy_from_slice(x);
                return Ok(true);
            }
            macro_rules! apply {
                ($a:expr,$b:expr,|$u:ident,$v:ident,$k:ident,$h:ident| $formula:expr,$first:expr,$second:expr) => {{
                    let ($k, $h) = ($first, $second);
                    y[..left].copy_from_slice(&x[..left]);
                    y[n - right..].copy_from_slice(&x[n - right..]);
                    let a = left.checked_add_signed($a).unwrap();
                    let b = left.checked_add_signed($b).unwrap();
                    crate::cpu::stream::sweep(&mut y[left..n - right], n - right - left >= $lanes, |start, chunk| {
                        let ax = &x[a + start..][..chunk.len()];
                        let bx = &x[b + start..][..chunk.len()];
                        let (packets, tail) = chunk.as_chunks_mut::<$lanes>();
                        let (xs, xt) = ax.as_chunks::<$lanes>();
                        let (ys, yt) = bx.as_chunks::<$lanes>();
                        if !packets.is_empty() {
                            let ($k, $h) = (<$packet>::splat($k), <$packet>::splat($h));
                            for ((dest, xx), yy) in packets.iter_mut().zip(xs).zip(ys) {
                                let ($u, $v) = (<$packet>::from(*xx), <$packet>::from(*yy));
                                *dest = ($formula).to_array();
                            }
                        }
                        for ((dest, &$u), &$v) in tail.iter_mut().zip(xt).zip(yt) {
                            *dest = $formula;
                        }
                    })?;
                    Ok(true)
                }};
            }
            match p.code.as_slice() {
                [
                    Sample(a),
                    Sample(b),
                    Binary(Op::Add),
                    Constant(k),
                    Binary(Op::Multiply),
                ] if N == 1 => apply!(a[0], b[0], |u, v, f, _g| (u + v) * f, constant(k), 0.0),
                [
                    Sample(a),
                    Constant(k),
                    Binary(Op::Multiply),
                    Sample(b),
                    Constant(h),
                    Binary(Op::Multiply),
                    Binary(Op::Add),
                ] if N == 1 => apply!(
                    a[0],
                    b[0],
                    |u, v, f, g| u * f + v * g,
                    constant(k),
                    constant(h)
                ),
                [
                    Sample(a),
                    Sample(b),
                    Binary(Op::Multiply),
                    Constant(k),
                    Binary(Op::Add),
                ] if center(a) && center(b) => apply!(0, 0, |u, v, f, _g| u * v + f, constant(k), 0.0),
                [
                    Sample(a),
                    Constant(k),
                    Binary(Op::Multiply),
                    Constant(h),
                    Binary(Op::Add),
                ] if center(a) => apply!(0, 0, |u, _v, f, g| u * f + g, constant(k), constant(h)),
                _ => Ok(false),
            }
        }
    }
}
native_formulas!(double, f64, 4, wide::f64x4);
native_formulas!(single, f32, 8, wide::f32x8);
