//! Scoped independent work on the current allocation. Every branch runs to completion
//! on ordinary errors. Mutations across branches do not form a single transaction.
use super::Runtime;
use crate::{Error, Result, policy};
use rayon::prelude::*;

fn dispatch<T: Send>(work: impl FnOnce(bool) -> T + Send) -> Result<T> {
    let rt = Runtime::active()?;
    let workers = rt.workers.as_ref().expect("active numerical allocation");
    if crate::workers::on_worker() {
        return Ok(work(rayon::current_num_threads() > 1));
    }
    let _permit = workers.enter();
    let mut job = Some(work);
    if let Some(value) = workers.team(false, |pool, _| {
        let f = job.take().unwrap();
        pool.install(|| f(true))
    }) {
        return Ok(value);
    }
    Ok(job.unwrap()(false))
}

fn failure(operation: &'static str, errors: Vec<(usize, Error)>) -> Error {
    let first = &errors[0].1;
    let mut e = Error::new(
        operation,
        first.category,
        first.reason,
        "independent branch failure",
    );
    e.branches = errors.into_boxed_slice();
    e
}

/// Evaluate two independent calculations under the active grant. Returns results in
/// argument order. Each failure retains its original cause in Error::branches.
pub fn join<A: Send, B: Send>(
    left: impl FnOnce() -> Result<A> + Send,
    right: impl FnOnce() -> Result<B> + Send,
) -> Result<(A, B)> {
    let target = policy::selection();
    let (a, b) = dispatch(move |parallel| {
        let a = move || {
            let _placement = policy::Scope::enter(target);
            left()
        };
        let b = move || {
            let _placement = policy::Scope::enter(target);
            right()
        };
        if parallel {
            rayon::join(a, b)
        } else {
            (a(), b())
        }
    })?;
    match (a, b) {
        (Ok(x), Ok(y)) => Ok((x, y)),
        (x, y) => Err(failure(
            "parallel.join",
            [(1, x.err()), (2, y.err())]
                .into_iter()
                .filter_map(|(i, e)| e.map(|e| (i, e)))
                .collect(),
        )),
    }
}

/// Apply a calculation to independent inputs, preserving input order. Accepts shared
/// or disjoint mutable borrows. An error does not cancel remaining inputs.
pub fn map<I, T, F>(inputs: I, calculate: F) -> Result<Vec<T>>
where
    I: IntoIterator,
    I::Item: Send,
    T: Send,
    F: Fn(I::Item) -> Result<T> + Sync + Send,
{
    Runtime::active()?;
    let values: Vec<_> = inputs.into_iter().collect();
    let target = policy::selection();
    let results: Vec<_> = dispatch(move |parallel| {
        let apply = |v| {
            let _placement = policy::Scope::enter(target);
            // Successful tasks need room for their own output, not a complete
            // diagnostic record for every input in a large ensemble.
            calculate(v).map_err(Box::new)
        };
        if parallel {
            values.into_par_iter().map(apply).collect()
        } else {
            values.into_iter().map(apply).collect()
        }
    })?;
    let mut output = Vec::with_capacity(results.len());
    let mut failures = Vec::new();
    for (i, result) in results.into_iter().enumerate() {
        match result {
            Ok(v) => output.push(v),
            Err(e) => failures.push((i + 1, *e)),
        }
    }
    if failures.is_empty() {
        Ok(output)
    } else {
        Err(failure("parallel.map", failures))
    }
}
