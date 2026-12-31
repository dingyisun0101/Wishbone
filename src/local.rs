//! A formula is built once. Every sample sees the same immutable input.
mod cpu;
mod expression;
pub(crate) mod projection;
use crate::{
    Axis, AxisRef, Category, DType, Domain, Error, Reason, Result, Scalar, Storage, Tensor,
    TensorSource, View,
    dtype::Op,
    index::{coords, length},
    memory::Allocation,
    runtime::{self, Owner},
    storage::Buffer,
};
pub(crate) use expression::Step;
pub use expression::{Boundary, Expression, Neighborhood};
use std::sync::Arc;

pub(crate) struct Program<D: Domain, T: DType, const N: usize> {
    pub(crate) code: Vec<Step<D, T, N>>,
    pub(crate) before: [usize; N],
    pub(crate) after: [usize; N],
    pub(crate) boundary: [Boundary; N],
}
impl<D: Domain, T: DType, const N: usize> Program<D, T, N> {
    fn empty(boundary: [Boundary; N]) -> Self {
        Self {
            code: Vec::new(),
            before: [0; N],
            after: [0; N],
            boundary,
        }
    }
    pub(crate) fn map(build: impl FnOnce(Expression<D, T, 0>) -> Expression<D, T, 0>) -> Self {
        let mut p = Self::empty([Boundary::PRESERVE; N]);
        p.code = build(Expression(vec![Step::Sample([])]))
            .0
            .into_iter()
            .map(|s| match s {
                Step::Sample(_) => Step::Sample([0; N]),
                Step::Constant(k) => Step::Constant(k),
                Step::Binary(op) => Step::Binary(op),
                Step::Function(f) => Step::Function(f),
                Step::Negate => Step::Negate,
                Step::Conjugate => Step::Conjugate,
            })
            .collect();
        p
    }
    pub(crate) fn stencil(
        boundary: [Boundary; N],
        build: impl FnOnce(Neighborhood<D, T, N>) -> Expression<D, T, N>,
    ) -> Self {
        let mut p = Self::empty(boundary);
        p.code = build(Neighborhood(std::marker::PhantomData)).0;
        for s in &p.code {
            if let Step::Sample(delta) = s {
                for (i, &d) in delta.iter().enumerate() {
                    if d < 0 {
                        p.before[i] = p.before[i].max(d.unsigned_abs());
                    } else {
                        p.after[i] = p.after[i].max(d as usize);
                    }
                }
            }
        }
        p
    }
    pub(crate) fn convolution<const K: usize>(
        shape: &[Axis; N],
        kernel: &impl TensorSource<D, T, K>,
        axes: [(impl Into<AxisRef>, Boundary); K],
    ) -> Result<Self> {
        let k = kernel.as_view();
        let mut p = Self::empty([Boundary::PRESERVE; N]);
        let mut order = [0; K];
        let mut seen = [false; N];
        if K == 0 {
            return Err(Error::new(
                "convolution",
                Category::Shape,
                Reason::Mismatch,
                "expected at least one kernel axis",
            ));
        }
        for (j, (axis, boundary)) in axes.into_iter().enumerate() {
            let d = axis.into().find(shape)?;
            if std::mem::replace(&mut seen[d], true) {
                return Err(Error::new(
                    "convolution",
                    Category::Index,
                    Reason::Duplicate,
                    "repeated convolution axis",
                ));
            }
            order[j] = d;
            p.boundary[d] = boundary;
            let n = k.plan.axes[j].len;
            if n.is_multiple_of(2) {
                return Err(Error::new(
                    "convolution",
                    Category::Shape,
                    Reason::Mismatch,
                    "kernel extents must be positive and odd",
                ));
            }
            p.before[d] = n / 2;
            p.after[d] = n / 2;
        }
        let weights = k.dense();
        for i in 0..length(&k.plan.axes)? {
            let weight = weights.map_or_else(|| k.get(i), |values| values[i]);
            if weight == Scalar::zero() {
                continue;
            }
            let pos = coords(&k.plan.axes, i);
            let mut delta = [0; N];
            for j in 0..K {
                let d = order[j];
                // Discrete convolution samples x[i-j] in kernel order.
                delta[d] = ((p.before[d] as i128) + 1 - pos[j] as i128) as isize;
            }
            let first = p.code.is_empty();
            // A pair of nonzero coefficients takes seven instructions.
            p.code
                .try_reserve(if first { 7 } else { 4 })
                .map_err(|_| Error::capacity("convolution"))?;
            p.code.extend([
                Step::Sample(delta),
                Step::Constant(weight),
                Step::Binary(Op::Multiply),
            ]);
            if !first {
                p.code.push(Step::Binary(Op::Add));
            }
        }
        if p.code.is_empty() {
            p.code.push(Step::Constant(Scalar::zero()));
        }
        Ok(p)
    }
    pub(crate) fn evaluate(self, v: &View<'_, D, T, N>) -> Result<Allocation<Scalar<D, T>>> {
        let n = length(&v.plan.axes)?;
        #[cfg(feature = "cuda")]
        if crate::accelerator::required() {
            return crate::accelerator::local(v, &self, n);
        }
        let mut out = Allocation::output(n)?;
        if n > 0 {
            cpu::evaluate(v, &self, &mut out)?;
        }
        Ok(out)
    }
}

pub(crate) fn create<D: Domain, T: DType, const N: usize>(
    v: View<'_, D, T, N>,
    name: &'static str,
    build: impl FnOnce(&[Axis; N]) -> Result<Program<D, T, N>>,
) -> Result<Tensor<D, T, N>> {
    runtime::run(
        name,
        Some(v.storage.id.observe()),
        T::NAME,
        length(&v.plan.axes)?,
        || {
            let data = build(&v.plan.axes)?.evaluate(&v)?;
            Ok(Tensor {
                lineage: v.plan.lineage(),
                axes: v.plan.axes,
                storage: Storage::allocated(Owner::fresh(), data),
            })
        },
    )
}
impl<D: Domain, T: DType, const N: usize> Tensor<D, T, N> {
    pub(crate) fn update_local(
        &mut self,
        name: &'static str,
        build: impl FnOnce(&[Axis; N]) -> Result<Program<D, T, N>>,
    ) -> Result<()> {
        runtime::run(
            name,
            Some(self.storage.id.observe()),
            T::NAME,
            self.storage.len,
            || {
                let p = build(&self.axes)?;
                let layout = self.storage.describe().layout;
                #[cfg(feature = "cuda")]
                let on_cpu = !crate::accelerator::required();
                #[cfg(not(feature = "cuda"))]
                let on_cpu = true;
                if name == "map"
                    && on_cpu
                    && let Buffer::Dense(data) = &mut self.storage.buffer
                    && let Some(values) = Arc::get_mut(data)
                    && cpu::map_in_place(&p, values)?
                {
                    return Ok(());
                }
                let data = p.evaluate(&self.as_view())?;
                // Commit only a complete update. The private allocation
                // header can stay in place, but generation metadata must
                // travel with the payload. Shared snapshots keep their old
                // allocation and its full reservation.
                if let Buffer::Dense(current) = &mut self.storage.buffer
                    && let Some(current) = Arc::get_mut(current)
                {
                    std::mem::replace(current, data).retire();
                } else {
                    self.storage.buffer = Buffer::Dense(Arc::new(data));
                    runtime::layout_changed(layout, self.storage.describe(), None);
                }
                Ok(())
            },
        )
    }
}

macro_rules! methods {
    ($d:ty,$t:ty,$n:expr,$result:ty) => {
        /// Evaluate one scalar formula at each entry. The closure builds the formula once.
        pub fn map<E: crate::local::projection::Apply<Self, $d, $t, $n, $result>>(
            self,
            build: impl FnOnce(crate::Expression<$d, $t, 0>) -> E,
        ) -> E::Mapped {
            let expression = build(crate::Expression(vec![crate::local::Step::Sample([])]));
            expression.apply(self, |source, e| {
                let p = crate::local::Program::map(|_| e);
                source.local("map", move |_| Ok(p))
            })
        }
        /// Evaluate a possibly nonlinear formula on signed offsets in visible axis order.
        pub fn stencil(
            self,
            boundary: [crate::Boundary; $n],
            build: impl FnOnce(crate::Neighborhood<$d, $t, $n>) -> crate::Expression<$d, $t, $n>,
        ) -> $result {
            let p = crate::local::Program::stencil(boundary, build);
            self.local("stencil", move |_| Ok(p))
        }
        /// Center an odd kernel along distinct named or one-based axes.
        /// Sum nonzero weights times oppositely displaced samples in kernel order.
        pub fn convolution<const K: usize>(
            self,
            kernel: &impl crate::TensorSource<$d, $t, K>,
            axes: [(impl Into<crate::AxisRef>, crate::Boundary); K],
        ) -> $result {
            self.local("convolution", move |shape| {
                crate::local::Program::convolution(shape, kernel, axes)
            })
        }
    };
}
pub(crate) use methods;
