//! Dense partial reductions. Each worker handles complete outputs, in the
//! same term order as a scan of the input's logical coordinates.
use crate::{DType, Domain, Reduction, Result, Scalar, View, dtype::Op};
use zerocopy::{FromBytes, IntoBytes};

#[derive(Clone, Copy)]
struct Step {
    len: usize,
    stride: usize,
}

fn offset(mut i: usize, axes: &[Step]) -> usize {
    let mut base = 0;
    for s in axes {
        base += (i % s.len) * s.stride;
        i /= s.len;
    }
    base
}

struct Plan<'a, V> {
    data: &'a [V],
    outputs: usize,
    // Both lists start at the fastest-changing dimension.
    free: &'a [Step],
    reduced: &'a [Step],
    width: usize,
}

impl<V: Copy + Send + Sync> Plan<'_, V> {
    fn evaluate<const EXTREME: bool>(
        &self,
        seed: V,
        combine: impl Fn(V, V) -> V + Sync,
    ) -> Result<Option<Vec<V>>> {
        let input = self.data;
        let outputs = self.outputs;
        let width = self.width;
        let terms = input.len() / outputs;
        // For adjacent free axes the input consists of identical slabs.
        // Keep common four-element runs and short slab counts visible to LLVM.
        if width == 4 && self.free.len() == 1 {
            let rows = input.as_chunks::<4>().0;
            let add = |s: V, row: &[V; 4]| {
                if EXTREME {
                    let [a, b, c, d] = *row;
                    combine(s, combine(combine(a, b), combine(c, d)))
                } else {
                    row.iter().copied().fold(s, &combine)
                }
            };
            let parallel = super::parallel(outputs, (super::GRAIN / terms).max(1), terms);
            macro_rules! slabs {
                ($count:literal) => {{
                    let slices: [_; $count] =
                        std::array::from_fn(|s| &rows[s * outputs..][..outputs]);
                    let entry = |i: usize| slices.iter().fold(seed, |s, slab| add(s, &slab[i]));
                    if !parallel {
                        let mut out = super::buffer(outputs)?;
                        out.extend((0..outputs).map(entry));
                        return Ok(Some(out));
                    }
                    // Four neighboring outputs share a contiguous run
                    // in every slab. Keep their accumulators independent
                    // so vectorization preserves each term's position.
                    const LANES: usize = 4;
                    let groups = slices.map(|slab| slab.as_chunks::<LANES>().0);
                    let calculate = |i: usize| {
                        let mut acc = [seed; LANES];
                        for slab in groups {
                            for (s, row) in acc.iter_mut().zip(&slab[i]) {
                                *s = add(*s, row);
                            }
                        }
                        acc
                    };
                    if let Some(mut out) =
                        super::groups_with_cost(outputs, false, terms, calculate)?
                    {
                        out.extend((out.len()..outputs).map(entry));
                        return Ok(Some(out));
                    }
                    // A tight workspace may have space for the exact
                    // result but no room for padding in the final group.
                    return super::groups_with_cost(outputs, false, terms, |i| [entry(i)]);
                }};
            }
            match rows.len() / outputs {
                1 => slabs!(1),
                2 => slabs!(2),
                3 => slabs!(3),
                4 => slabs!(4),
                _ => {}
            }
        }
        // Decode a free coordinate once for consecutive outputs. Reuse
        // those offsets across all the terms of their reduction.
        let mut out = super::buffer(outputs)?;
        out.resize(outputs, seed);
        let run = self.free[0].len;
        let grain = (super::GRAIN / terms).max(128);
        super::blocks(&mut out, grain, terms, |start, dst| {
            let mut i = start;
            let mut remaining = dst;
            while !remaining.is_empty() {
                let count = (run - i % run).min(remaining.len());
                let (group, rest) = remaining.split_at_mut(count);
                let base = offset(i, self.free);
                for j in 0..terms / width {
                    let origin = base + offset(j, self.reduced);
                    let source = &input[origin..][..count * width];
                    macro_rules! blocks {
                        ($w:literal) => {{
                            for (v, row) in group.iter_mut().zip(source.as_chunks::<$w>().0) {
                                *v = row.iter().copied().fold(*v, &combine)
                            }
                        }};
                    }
                    match width {
                        1 => blocks!(1),
                        2 => blocks!(2),
                        3 => blocks!(3),
                        4 => blocks!(4),
                        8 => blocks!(8),
                        _ => {
                            for (v, row) in group.iter_mut().zip(source.chunks_exact(width)) {
                                *v = row.iter().copied().fold(*v, &combine)
                            }
                        }
                    }
                }
                remaining = rest;
                i += count;
            }
            Ok(())
        })?;
        Ok(Some(out))
    }
}

pub(crate) fn partial<D: Domain, T: DType, const N: usize>(
    view: &View<'_, D, T, N>,
    selected: [bool; N],
    outputs: usize,
    reduction: Reduction,
) -> Result<Option<Vec<Scalar<D, T>>>> {
    if !T::NATIVE_FLOAT || outputs < 2 {
        return Ok(None);
    }
    let Some(input) = view.dense() else {
        return Ok(None);
    };
    if input.is_empty() {
        return Ok(None);
    }
    let mut free = [Step { len: 1, stride: 1 }; N];
    let mut reduced = free;
    let (mut f, mut r) = (0, 0);
    let mut stride = 1;
    // Coalesce adjacent axes of the same kind without allocating a map.
    for (&axis_is_reduced, axis) in selected.iter().zip(&view.plan.axes).rev() {
        let (list, n) = if axis_is_reduced {
            (&mut reduced, &mut r)
        } else {
            (&mut free, &mut f)
        };
        if *n > 0 && list[*n - 1].stride * list[*n - 1].len == stride {
            list[*n - 1].len *= axis.len;
        } else {
            list[*n] = Step {
                len: axis.len,
                stride,
            };
            *n += 1;
        }
        stride *= axis.len;
    }
    let inner = usize::from(reduced[0].stride == 1);
    let plan = Plan {
        data: input,
        outputs,
        free: &free[..f],
        reduced: &reduced[inner..r],
        width: if inner == 1 { reduced[0].len } else { 1 },
    };
    let ordered = matches!(reduction, Reduction::MINIMUM | Reduction::MAXIMUM)
        && matches!(&view.storage.buffer,crate::storage::Buffer::Dense(data)
            if input.len()==data.len() && data.all_finite());
    compute(plan, reduction, ordered)
}

fn compute<D: Domain, T: DType>(
    plan: Plan<'_, Scalar<D, T>>,
    reduction: Reduction,
    ordered: bool,
) -> Result<Option<Vec<Scalar<D, T>>>> {
    match reduction {
        Reduction::SUM => plan.evaluate::<false>(Scalar::zero(), |a, b| {
            a.binary(Op::Add, b).expect("native sum")
        }),
        Reduction::PRODUCT => plan.evaluate::<false>(Scalar::one(), |a, b| {
            a.binary(Op::Multiply, b).expect("native product")
        }),
        _ => {
            // A strict comparison preserves the first signed zero. A
            // contiguous full owner can reuse its finite-component check.
            // Inspect only the visible range for a slice. NaNs take the
            // canonical path to identify the first unordered comparison.
            macro_rules! real {
                ($f:ty) => {{
                    let value = |v: Scalar<D, T>| <$f>::read_from_bytes(v.as_bytes()).unwrap();
                    let seed = |f: $f| Scalar::read_from_bytes(f.as_bytes()).unwrap();
                    if !ordered
                        && plan
                            .data
                            .iter()
                            .fold(false, |bad, &x| bad | value(x).is_nan())
                    {
                        return Ok(None);
                    }
                    if reduction == Reduction::MINIMUM {
                        plan.evaluate::<true>(seed(<$f>::INFINITY), |a, b| {
                            let (a, b) = (value(a), value(b));
                            seed(if b < a { b } else { a })
                        })
                    } else {
                        plan.evaluate::<true>(seed(<$f>::NEG_INFINITY), |a, b| {
                            let (a, b) = (value(a), value(b));
                            seed(if b > a { b } else { a })
                        })
                    }
                }};
            }
            match T::NAME {
                "F32" => real!(f32),
                "F64" => real!(f64),
                _ => Ok(None),
            }
        }
    }
}
