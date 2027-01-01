// From staged-physics 4ec803e. See THIRD_PARTY.md.
//! Independent whole-array RK4. Pairwise bond assembly avoids the optimized stencil.

use crate::State;

/// Materialize (dq/dt, dv/dt), visiting every connecting spring exactly once.
fn derivative(y: &State, c: f64) -> State {
    let mut a: Vec<_> = y.q.iter().map(|q| -q).collect();
    for (i, bond) in y.q.windows(2).enumerate() {
        let f = c * (bond[1] - bond[0]);
        a[i] += f;
        a[i + 1] -= f;
    }
    State {
        q: y.v.clone(),
        v: a,
    }
}

/// Form a private stage state from the original state and one derivative.
fn stage(base: &State, k: &State, scale: f64) -> State {
    let advance = |a: &[f64], b: &[f64]| a.iter().zip(b).map(|(x, dx)| x + scale * dx).collect();
    State {
        q: advance(&base.q, &k.q),
        v: advance(&base.v, &k.v),
    }
}

/// Classical RK4 with the specified left-associated weighted sum.
pub(super) fn step(y: &mut State, c: f64, h: f64) {
    let a = derivative(y, c);
    let b = derivative(&stage(y, &a, h / 2.0), c);
    let d = derivative(&stage(y, &b, h / 2.0), c);
    let e = derivative(&stage(y, &d, h), c);
    let combine = |field: &mut [f64], a: &[f64], b: &[f64], d: &[f64], e: &[f64]| {
        for (i, x) in field.iter_mut().enumerate() {
            *x += (h / 6.0) * (a[i] + 2.0 * b[i] + 2.0 * d[i] + e[i]);
        }
    };
    combine(&mut y.q, &a.q, &b.q, &d.q, &e.q);
    combine(&mut y.v, &a.v, &b.v, &d.v, &e.v);
}

/// Explicit reduction tree, independent of both native reduction kernels.
pub(super) fn energy(y: &State, c: f64) -> f64 {
    let mut terms: Vec<_> =
        y.q.iter()
            .zip(&y.v)
            .enumerate()
            .map(|(i, (&q, &v))| {
                let dx = y.q.get(i + 1).copied().unwrap_or(q) - q;
                (v * v + q * q + c * (dx * dx)) / 2.0
            })
            .collect();
    while terms.len() > 1 {
        terms = terms
            .chunks(256)
            .map(|block| {
                let mut level = block.to_vec();
                level.resize(256, 0.0);
                while level.len() > 1 {
                    let (a, b) = level.split_at(level.len() / 2);
                    level = a.iter().zip(b).map(|(l, r)| l + r).collect();
                }
                level[0]
            })
            .collect();
    }
    terms[0]
}
