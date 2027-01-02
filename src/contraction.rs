//! Canonical CPU contractions. Pairing is resolved once, before any candidate output is written.
use crate::accelerator::Route;
use crate::{
    Axis, Calculation, DType, Domain, Pairing, Reason, Result, Scalar, Storage, Tensor,
    TensorSource, View, ViewMut,
    destination::{Output, Owned, Slot},
    dtype::Op,
    index::{coords, length, mismatch, position, problem},
    runtime::run,
    storage::buffer,
    tensor::{Alignment, FreeIndices},
    view::commit,
};

/// One explicitly paired summation axis, identified by role or position.
/// A two-tuple uses identity alignment. A third item supplies the correspondence.
pub struct ContractPair(crate::AxisRef, crate::AxisRef, Pairing);
impl<L: Into<crate::AxisRef>, R: Into<crate::AxisRef>> From<(L, R)> for ContractPair {
    fn from((l, r): (L, R)) -> Self {
        Self(l.into(), r.into(), Pairing::ALIGNED)
    }
}
impl<L: Into<crate::AxisRef>, R: Into<crate::AxisRef>> From<(L, R, Pairing)> for ContractPair {
    fn from((l, r, p): (L, R, Pairing)) -> Self {
        Self(l.into(), r.into(), p)
    }
}
impl From<&(usize, usize)> for ContractPair {
    fn from(pair: &(usize, usize)) -> Self {
        (*pair).into()
    }
}
/// Per summation index, map a position in the left order to its matching right position.
struct Pair {
    i: usize,
    j: usize,
    left: [Axis; 1],
    right: [Axis; 1],
    map: Alignment<1>,
}
impl Pair {
    fn new(i: usize, j: usize, a: &Axis, b: &Axis, pairing: Pairing) -> Result<Self> {
        let left = [a.clone()];
        let right = [b.clone()];
        let map = Alignment::new(&left, &right, pairing)?;
        Ok(Self {
            i,
            j,
            left,
            right,
            map,
        })
    }
    fn matched(&self, k: usize) -> usize {
        self.map.offset(&self.left, &self.right, k)
    }
}
fn offset(axes: &[Axis], indices: &[usize]) -> usize {
    axes.iter()
        .zip(indices)
        .fold(0, |n, (axis, &i)| n * axis.len + i)
}

/// Accumulate across independent columns. A lane never combines adjacent
/// summands, so changing the number of workers cannot regroup a dot product.
fn dense_rows<D: Domain, T: DType, const L: usize>(
    a: &View<'_, D, T, L>,
    b: &[Scalar<D, T>],
    pair: &Pair,
    cols: usize,
    n: usize,
) -> Result<Vec<Scalar<D, T>>> {
    let inner = a.plan.axes[1].len;
    let mut values = buffer(n)?;
    values.resize(n, Scalar::zero());
    if n == 0 || inner == 0 {
        return Ok(values);
    }
    let grain = cols * (crate::cpu::GRAIN / cols / inner).max(1);
    crate::cpu::blocks(&mut values, grain, inner, |start, chunk| {
        let mut vectorized = false;
        for (r, row) in chunk.chunks_exact_mut(cols).enumerate() {
            let base = (start / cols + r) * inner;
            for k in 0..inner {
                let factor = a.get(base + k);
                let p = pair.matched(k) * cols;
                let right = &b[p..p + cols];
                vectorized |= crate::cpu::products::add_scaled(row, factor, right)?;
            }
        }
        if vectorized {
            crate::runtime::used_simd();
        }
        Ok(())
    })?;
    Ok(values)
}

/// Skip implicit zeros only when they cannot produce an exceptional value.
/// Stored entries are sorted so both orientations visit every row's summands
/// in order. The CPU can apply both orientations directly.
fn sparse_vector<D: Domain, T: DType, const L: usize, const R: usize>(
    a: &View<'_, D, T, L>,
    b: &View<'_, D, T, R>,
    pair: &Pair,
) -> Result<Option<Storage<D, T>>> {
    let wrap = |data| Storage::allocated(crate::runtime::Owner::fresh(), data);
    let Some(transposed) = a.plan.matrix_transposed() else {
        return Ok(None);
    };
    let n = a.plan.axes[0].len;
    let k = a.plan.axes[1].len;
    if a.storage.len != n.saturating_mul(k) {
        return Ok(None);
    }
    use crate::storage::Buffer;
    let entries = match &a.storage.buffer {
        Buffer::Uniform(bg) if *bg == Scalar::zero() => None,
        Buffer::Sparse(bg, entries) if *bg == Scalar::zero() => {
            (!entries.is_empty()).then_some(entries)
        }
        _ => return Ok(None),
    };
    if matches!(T::FORMAT, crate::Format::Binary { .. }) {
        if !T::NATIVE_FLOAT && !matches!(T::NAME, "F16" | "F8E5M2" | "BF16") {
            return Ok(None);
        }
        // The sparse shortcut may omit products only for finite inputs.
        // Cache only a complete contiguous owner.
        let finite = if let Buffer::Uniform(value) = &b.storage.buffer {
            value.finite()
        } else if let Buffer::Dense(values) = &b.storage.buffer
            && b.plan.span() == Some(0..values.len())
        {
            values.all_finite()
        } else if let Some(data) = b.dense() {
            data.iter().all(Scalar::finite)
        } else {
            (0..k).all(|i| b.get(i).finite())
        };
        if !finite {
            return Ok(None);
        }
    }
    let Some(entries) = entries else {
        // A zero operator can be uniform or have lost its last exception.
        // Never expand the matrix or read the same uniform input k times.
        #[cfg(feature = "cuda")]
        if n > 0 && k > 0 && crate::accelerator::required() {
            return crate::accelerator::zero_output(n).map(Some);
        }
        let out = crate::memory::Allocation::filled(n, Scalar::zero())?;
        return Ok(Some(wrap(out)));
    };
    #[cfg(feature = "cuda")]
    if n > 0 && k > 0 && crate::accelerator::required() {
        let x = crate::accelerator::operand(b, pair.map.direct, k, |i| pair.matched(i))?;
        return crate::accelerator::sparse_vector(entries, &x.data, n, transposed, x.key).map(Some);
    }
    if n > 0
        && k > 0
        && T::NATIVE_FLOAT
        && pair.map.direct
        && let Some(x) = b.dense()
        && let Some(plan) = entries.index(n, k, transposed)
    {
        return Ok(crate::cpu::sparse::multiply(plan, x)?
            .map(|output| Storage::allocated(crate::runtime::Owner::fresh(), output)));
    }
    let mut values = crate::memory::Allocation::filled(n, Scalar::zero())?;
    if n == 0 || k == 0 {
        return Ok(Some(wrap(values)));
    }
    if T::NATIVE_FLOAT
        && pair.map.direct
        && let Some(x) = b.dense()
    {
        // In row-major order adjacent entries usually stay on one row or
        // advance by one. Only a gap of empty rows needs integer division.
        let walk = |range: std::ops::Range<usize>, start: usize, stride: usize| {
            let mut row = start;
            let mut base = row * stride;
            entries[range].iter().map(move |&(p, value)| {
                if p >= base + stride {
                    base += stride;
                    row += 1;
                    if p >= base + stride {
                        row = p / stride;
                        base = row * stride;
                    }
                }
                (row, p - base, value)
            })
        };
        if transposed {
            // Interleaved destinations retain their original summation order.
            for (column, row, a) in walk(0..entries.len(), 0, n) {
                let y = &mut values[row];
                *y = y.binary(Op::Add, a.binary(Op::Multiply, x[column])?)?;
            }
        } else {
            let cost = entries.len().div_ceil(n).max(1);
            let grain = (crate::cpu::GRAIN / cost).max(1);
            crate::cpu::blocks(&mut values, grain, cost, |start, chunk| {
                let begin = if start == 0 {
                    0
                } else {
                    entries.partition_point(|e| e.0 < start * k)
                };
                let end = start + chunk.len();
                let finish = if end == n {
                    entries.len()
                } else {
                    entries.partition_point(|e| e.0 < end * k)
                };
                for (row, column, a) in walk(begin..finish, start, k) {
                    let y = &mut chunk[row - start];
                    *y = y.binary(Op::Add, a.binary(Op::Multiply, x[column])?)?;
                }
                Ok(())
            })?;
        }
        return Ok(Some(wrap(values)));
    }
    // A transposed traversal interleaves rows. Keep the first error in logical
    // row order even when a later row encounters an overflow sooner.
    let mut failure = None;
    let mut first = n;
    for &(i, value) in entries.iter() {
        let (r, c) = if transposed {
            (i % n, i / n)
        } else {
            (i / k, i % k)
        };
        if r >= first {
            continue;
        }
        match value
            .binary(Op::Multiply, b.get(pair.matched(c)))
            .and_then(|term| values[r].binary(Op::Add, term))
        {
            Ok(next) => values[r] = next,
            Err(e) => {
                failure = Some(e.at(vec![r + 1, c + 1]));
                first = r;
            }
        }
    }
    failure.map_or_else(|| Ok(Some(wrap(values))), Err)
}

/// Recover a canonical operand address for a packed row and term. The
/// failure path uses this same mapping even when the data stayed resident.
fn operand_offset<const N: usize>(
    axes: &[Axis; N],
    used: &[bool; N],
    pairs: &[Pair],
    right: bool,
    mut f: usize,
    mut s: usize,
) -> usize {
    let mut c = [0; N];
    for j in (0..N).rev() {
        if !used[j] {
            c[j] = f % axes[j].len;
            f /= axes[j].len;
        }
    }
    for p in pairs.iter().rev() {
        let j = if right { p.j } else { p.i };
        let t = s % axes[j].len;
        s /= axes[j].len;
        c[j] = if right { p.matched(t) } else { t };
    }
    offset(axes, &c)
}

fn canonical<const N: usize>(pairs: &[Pair], right: bool) -> bool {
    pairs.iter().enumerate().all(|(i, p)| {
        if right {
            p.j == i && p.map.direct
        } else {
            p.i == N - pairs.len() + i
        }
    })
}

/// Matrix axes on either side of a flattened contraction. Materialize only
/// operands whose logical index order differs from the product's order.
fn operand<'a, D: Domain, T: DType, const N: usize>(
    v: &View<'a, D, T, N>,
    used: [bool; N],
    pairs: &[Pair],
    right: bool,
    k: usize,
) -> Result<std::borrow::Cow<'a, [Scalar<D, T>]>> {
    let axes = &v.plan.axes;
    let n = length(axes)?;
    if canonical::<N>(pairs, right) {
        if let Some(data) = v.dense() {
            return Ok(std::borrow::Cow::Borrowed(data));
        }
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            return crate::accelerator::values(v);
        }
        return crate::cpu::generate(n, 1, |i| Ok(v.get(i))).map(std::borrow::Cow::Owned);
    }
    let free = n / k;
    crate::cpu::generate(n, N, |i| {
        let (f, s) = if right {
            (i % free, i / free)
        } else {
            (i / k, i % k)
        };
        Ok(v.get(operand_offset(axes, &used, pairs, right, f, s)))
    })
    .map(std::borrow::Cow::Owned)
}

/// Evaluate only matching products. Free indices keep their original left-to-right order.
pub(crate) fn product<D: Domain, T: DType, const L: usize, const R: usize, O: FreeIndices<D, T>>(
    left: &View<'_, D, T, L>,
    right: &View<'_, D, T, R>,
    pairs: impl IntoIterator<Item = impl Into<ContractPair>>,
    tensor_product: bool,
    same: bool,
) -> Result<O> {
    let a = &left.plan.axes;
    let b = &right.plan.axes;
    let mut used_a = [false; L];
    let mut used_b = [false; R];
    let mut contracted = Vec::new();
    let mut sum_axes = Vec::new();
    for raw in pairs {
        let ContractPair(l, r, pairing) = raw.into();
        let (i, j) = (l.find(a)?, r.find(b)?);
        if used_a[i] || used_b[j] {
            return Err(problem(Reason::Duplicate, "axis contracted twice"));
        }
        used_a[i] = true;
        used_b[j] = true;
        contracted.push(Pair::new(i, j, &a[i], &b[j], pairing)?);
        sum_axes.push(a[i].clone());
    }
    if !tensor_product && contracted.is_empty() {
        return Err(mismatch("use tensor_product for no contracted indices"));
    }
    let free: Vec<_> = a
        .iter()
        .chain(b.iter())
        .zip(used_a.into_iter().chain(used_b))
        .filter(|(_, summed)| !*summed)
        .map(|(axis, _)| axis.clone())
        .collect();
    if free.len() != O::ORDER || same && (free.is_empty() || free.as_slice() != a) {
        return Err(mismatch(
            "incompatible free axes for contraction destination",
        ));
    }
    let n = length(&free)?;
    let k = length(&sum_axes)?;
    // A library kernel can skip structural zeros. Validate exceptional
    // inputs in logical order, including implicit terms, before dispatch.
    if n != 0
        && k != 0
        && matches!(T::FORMAT, crate::Format::Binary { .. })
        && !(left.storage.all_finite() && right.storage.all_finite())
    {
        let columns = length(b)? / k;
        for result in 0..n {
            for term in 0..k {
                let i = operand_offset(a, &used_a, &contracted, false, result / columns, term);
                let j = operand_offset(b, &used_b, &contracted, true, result % columns, term);
                left.get(i)
                    .check_binary(Op::Multiply, &right.get(j))
                    .map_err(|e| e.at(coords(a, i).to_vec()))?;
            }
        }
    }
    if L == 2
        && R == 1
        && let [pair] = contracted.as_slice()
        && pair.i == 1
        && pair.j == 0
        && let Some(values) = sparse_vector(left, right, pair)?
    {
        return O::from_storage(free, values);
    }
    #[cfg(feature = "cuda")]
    if crate::accelerator::required()
        || (!tensor_product
            && k > 0
            && contracted
                .iter()
                .enumerate()
                .all(|(i, p)| p.i == L - contracted.len() + i && p.j == i && p.map.direct)
            && crate::accelerator::prefer(
                crate::accelerator::Op::Product,
                left,
                right,
                [length(a)? / k, k, length(b)? / k, 1],
            ))
    {
        use crate::accelerator::{self as gpu, Op};
        if n == 0 || k == 0 {
            let mut data = buffer(n)?;
            data.resize(n, Scalar::zero());
            return O::assemble(free, data);
        }
        let op = if tensor_product {
            Op::Outer
        } else {
            Op::Product
        };
        let pack_x = !canonical::<L>(&contracted, false);
        let pack_y = !canonical::<R>(&contracted, true);
        let key_x = if pack_x {
            gpu::transposed_key(left)
        } else {
            gpu::key(left)
        };
        let key_y = if !pack_y {
            gpu::key(right)
        } else if contracted.iter().all(|p| p.map.direct) {
            gpu::transposed_key(right)
        } else {
            None
        };
        let keys = [key_x, key_y];
        let sizes = [length(a)?, length(b)?];
        let dims = [sizes[0] / k, k, sizes[1] / k, 1];
        let locate = |mut e: crate::Error| {
            let (row, term) = match e.coordinate[..] {
                [out, term] => ((out - 1) / dims[2], term - 1),
                [out] if tensor_product => ((out - 1) / dims[2], 0),
                _ => return e,
            };
            let p = operand_offset(a, &used_a, &contracted, false, row, term);
            if !left.plan.contiguous() {
                e.owner_coordinate = left.plan.owner_coordinate(left.plan.resolve(p));
            }
            e.at(coords(a, p).to_vec())
        };
        if keys.iter().all(Option::is_some)
            && (pack_x || pack_y || left.dense().is_none() || right.dense().is_none())
            && let Some(data) =
                gpu::resident::<D, T>(op, dims, sizes, n, keys.clone()).map_err(locate)?
        {
            return O::from_storage(free, data);
        }
        let x = operand(left, used_a, &contracted, false, k)?;
        let y = operand(right, used_b, &contracted, true, k)?;
        let data = gpu::retained(op, dims, &x, &y, n, keys).map_err(locate)?;
        return O::from_storage(
            free,
            Storage::allocated(crate::runtime::Owner::fresh(), data),
        );
    }
    if !tensor_product
        && n > 0
        && k > 0
        && T::NATIVE_FLOAT
        && (D::COUNT == 1 || !crate::Runtime::active()?.bitwise_policy())
        && matches!(left.storage.buffer, crate::storage::Buffer::Dense(_))
        && matches!(right.storage.buffer, crate::storage::Buffer::Dense(_))
    {
        use crate::cpu::products::{self, Matrix};
        let rows = length(a)? / k;
        let cols = n / rows;
        if let [pair] = contracted.as_slice()
            && pair.i == 1
            && pair.j == 0
            && pair.map.direct
            && let (Some(x), Some(y)) = (Matrix::view(left), Matrix::view(right))
            && let Some(data) = products::product(x, y, [rows, k, cols])?
        {
            return O::assemble(free, data);
        }
        if cols == 1 || !crate::Runtime::active()?.bitwise_policy() {
            let x = operand(left, used_a, &contracted, false, k)?;
            let y = operand(right, used_b, &contracted, true, k)?;
            if let Some(data) =
                products::product(Matrix::rows(&x, k), Matrix::rows(&y, cols), [rows, k, cols])?
            {
                return O::assemble(free, data);
            }
        }
    }
    if L == 2
        && let [pair] = contracted.as_slice()
        && pair.i == 1
        && pair.j == 0
    {
        if R == 2
            && T::NATIVE_FLOAT
            && let Some(data) = right.dense()
        {
            return O::assemble(free, dense_rows(left, data, pair, b[1].len, n)?);
        }
        if R == 2
            && T::NATIVE_FLOAT
            && D::COUNT == 1
            && matches!(right.storage.buffer, crate::storage::Buffer::Dense(_))
        {
            let packed = crate::cpu::generate(length(b)?, 1, |i| Ok(right.get(i)))?;
            return O::assemble(free, dense_rows(left, &packed, pair, b[1].len, n)?);
        }
    }
    let values = crate::cpu::generate(n, k, |index| {
        let mut ca = [0; L];
        let mut cb = [0; R];
        let mut rem = index;
        for ((axis, c), bound) in a
            .iter()
            .zip(&mut ca)
            .zip(used_a)
            .chain(b.iter().zip(&mut cb).zip(used_b))
            .rev()
        {
            if !bound {
                *c = rem % axis.len;
                rem /= axis.len;
            }
        }
        let mut sum = Scalar::zero();
        for j in 0..k {
            let mut rem = j;
            for p in contracted.iter().rev() {
                let value = rem % a[p.i].len;
                rem /= a[p.i].len;
                ca[p.i] = value;
                cb[p.j] = p.matched(value);
            }
            let i = offset(a, &ca);
            let term = left
                .get(i)
                .binary(Op::Multiply, right.get(offset(b, &cb)))
                .map_err(|e| e.at(coords(a, i).to_vec()))?;
            // A tensor product has no summation and must preserve a negative zero product.
            sum = if tensor_product {
                term
            } else {
                sum.binary(Op::Add, term)
                    .map_err(|e| e.at(coords(a, i).to_vec()))?
            };
        }
        Ok(sum)
    })?;
    O::assemble(free, values)
}
pub(crate) fn trace<D: Domain, T: DType, const N: usize, O: FreeIndices<D, T>>(
    view: &View<'_, D, T, N>,
    axes: (usize, usize),
    pairing: Pairing,
) -> Result<O> {
    let (i, j) = (position(axes.0, N)?, position(axes.1, N)?);
    if i == j {
        return Err(problem(Reason::Duplicate, "trace needs distinct axes"));
    }
    let a = &view.plan.axes;
    let pair = Pair::new(i, j, &a[i], &a[j], pairing)?;
    let free: Vec<_> = a
        .iter()
        .enumerate()
        .filter(|(k, _)| *k != i && *k != j)
        .map(|(_, x)| x.clone())
        .collect();
    if free.len() != O::ORDER {
        return Err(mismatch("trace result order"));
    }
    let n = length(&free)?;
    #[cfg(feature = "cuda")]
    if crate::accelerator::required() && n > 0 && a[i].len > 0 {
        use crate::accelerator::{self as gpu, Op};
        let k = a[i].len;
        let diagonal = |idx: usize| {
            let mut c = [0; N];
            let mut rem = idx / k;
            for axis in (0..N).rev() {
                if axis != i && axis != j {
                    c[axis] = rem % a[axis].len;
                    rem /= a[axis].len;
                }
            }
            c[i] = idx % k;
            c[j] = pair.matched(idx % k);
            offset(a, &c)
        };
        let packed = crate::cpu::generate(n * k, N, |idx| Ok(view.get(diagonal(idx))))?;
        let data = gpu::retained(Op::Sum, [n, k, 1, 1], &packed, &[], n, [None, None]).map_err(
            |mut e| {
                if let [index] = e.coordinate[..] {
                    let p = diagonal(index - 1);
                    if !view.plan.contiguous() {
                        e.owner_coordinate = view.plan.owner_coordinate(view.plan.resolve(p));
                    }
                    e.at(coords(a, p).to_vec())
                } else {
                    e
                }
            },
        )?;
        return O::from_storage(
            free,
            Storage::allocated(crate::runtime::Owner::fresh(), data),
        );
    }
    let values = crate::cpu::generate(n, a[i].len, |index| {
        let mut rem = index;
        let mut c = [0; N];
        for k in (0..N).rev() {
            if k != i && k != j {
                c[k] = rem % a[k].len;
                rem /= a[k].len;
            }
        }
        let mut sum = Scalar::zero();
        for p in 0..a[i].len {
            c[i] = p;
            c[j] = pair.matched(p);
            let flat = offset(a, &c);
            sum = sum
                .binary(Op::Add, view.get(flat))
                .map_err(|e| e.at(coords(a, flat).to_vec()))?;
        }
        Ok(sum)
    })?;
    O::assemble(free, values)
}

macro_rules! independent {
    ($input:ty,$slot:ty) => {
        impl<D: Domain, T: DType, const N: usize> Calculation<$input, $slot> {
            /// Sum over one-based pairs of distinct input axes. No implicit conjugation.
            pub fn tensor_contraction<O: FreeIndices<D, T>, const M: usize>(
                self,
                rhs: &impl TensorSource<D, T, M>,
                pairs: impl IntoIterator<Item = impl Into<ContractPair>>,
            ) -> Result<Output<O>> {
                let _placement = self.enter(Route::Algebra("tensor_contraction"))?;
                let v = Slot::get(&self.slot).as_view();
                run(
                    "tensor_contraction",
                    Some(v.storage.id.observe()),
                    T::NAME,
                    length(&v.plan.axes)?,
                    || product(&v, &rhs.as_view(), pairs, false, false).map(Output::ready),
                )
            }
            /// Multiply all pairs of entries, keeping the axes of both operands.
            pub fn tensor_product<O: FreeIndices<D, T>, const M: usize>(
                self,
                rhs: &impl TensorSource<D, T, M>,
            ) -> Result<Output<O>> {
                let _placement = self.enter(Route::Algebra("tensor_product"))?;
                let v = Slot::get(&self.slot).as_view();
                run(
                    "tensor_product",
                    Some(v.storage.id.observe()),
                    T::NAME,
                    length(&v.plan.axes)?,
                    || {
                        product(
                            &v,
                            &rhs.as_view(),
                            std::iter::empty::<ContractPair>(),
                            true,
                            false,
                        )
                        .map(Output::ready)
                    },
                )
            }
            /// Sum corresponding diagonal entries and retain all other axes.
            pub fn trace<O: FreeIndices<D, T>>(
                self,
                axes: (impl Into<crate::AxisRef>, impl Into<crate::AxisRef>),
                pairing: Pairing,
            ) -> Result<Output<O>> {
                let _placement = self.enter(Route::Reduction("trace"))?;
                let v = Slot::get(&self.slot).as_view();
                run(
                    "trace",
                    Some(v.storage.id.observe()),
                    T::NAME,
                    length(&v.plan.axes)?,
                    || {
                        trace(
                            &v,
                            (
                                axes.0.into().find(&v.plan.axes)? + 1,
                                axes.1.into().find(&v.plan.axes)? + 1,
                            ),
                            pairing,
                        )
                        .map(Output::ready)
                    },
                )
            }
        }
    };
}
independent!(Tensor<D,T,N>,&Tensor<D,T,N>);
independent!(Tensor<D,T,N>,Owned<Tensor<D,T,N>>);
independent!(View<'_, D, T, N>, &View<'_, D, T, N>);
independent!(ViewMut<'_, D, T, N>, &ViewMut<'_, D, T, N>);

impl<D: Domain, T: DType, const N: usize> Calculation<Tensor<D, T, N>, &mut Tensor<D, T, N>> {
    /// Replace the receiver only if every ordered free axis is preserved.
    pub fn tensor_contraction<const M: usize>(
        self,
        rhs: &impl TensorSource<D, T, M>,
        pairs: impl IntoIterator<Item = impl Into<ContractPair>>,
    ) -> Result<Self> {
        self.step(Route::Algebra("tensor_contraction"), |t| {
            t.observed("tensor_contraction", || {
                let mut next: Tensor<D, T, N> =
                    product(&t.as_view(), &rhs.as_view(), pairs, false, true)?;
                next.storage.id = t.storage.id.clone();
                Ok(next)
            })
        })
    }
}
impl<D: Domain, T: DType, const N: usize>
    Calculation<ViewMut<'_, D, T, N>, &mut ViewMut<'_, D, T, N>>
{
    /// Evaluate from the original entries and update only the addressed region.
    pub fn tensor_contraction<const M: usize>(
        self,
        rhs: &impl TensorSource<D, T, M>,
        pairs: impl IntoIterator<Item = impl Into<ContractPair>>,
    ) -> Result<Self> {
        let _placement = self.enter(Route::Algebra("tensor_contraction"))?;
        let v = &mut *self.slot;
        run(
            "tensor_contraction",
            Some(v.storage.id.observe()),
            T::NAME,
            length(&v.plan.axes)?,
            || {
                let next: Tensor<D, T, N> =
                    product(&v.as_view(), &rhs.as_view(), pairs, false, true)?;
                commit(
                    v.storage,
                    next.storage
                        .iter()
                        .enumerate()
                        .map(|(i, x)| (v.plan.resolve(i), x)),
                )
            },
        )?;
        Ok(self)
    }
}
