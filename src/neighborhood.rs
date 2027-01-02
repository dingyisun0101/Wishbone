//! Immutable field reads and ordered, checked endpoint recurrences.
use crate::accelerator::Route;
use crate::{
    destination::{Output, Slot},
    dtype::Op,
    family::MemberType,
    geometry::UnorderedPairs,
    index::{coords, length, mismatch},
    memory::{Allocation, Claim, PlanSlot},
    runtime::Owner,
    *,
};
use std::sync::Arc;

#[derive(Clone, Copy, Debug, Default)]
struct Endpoints {
    vertices: [usize; 2],
    occurrences: [usize; 2],
}
#[derive(Clone, Copy, Debug, Default)]
struct Occurrence {
    edge: usize,
    side: usize,
}
/// Immutable membership metadata follows one validated graph revision.
/// Both directions share a single evictable list of incidence positions.
#[derive(Debug)]
pub(crate) struct Prepared {
    vertices: Axis,
    edges: Axis,
    plan: Arc<PlanSlot<Plan>>,
}
impl<G: Direction> Graph<G, Binary> {
    fn prepared(&self) -> Result<&Prepared> {
        if let Some(p) = self.visits.get() {
            return Ok(p);
        }
        let r = self.records();
        let vertices = r.vertices.axis();
        let edges = r.edges.axis();
        Ok(self.visits.get_or_init(|| Prepared {
            vertices,
            edges,
            plan: PlanSlot::empty(),
        }))
    }
}
#[derive(Debug)]
struct Plan {
    pairs: Vec<Endpoints>,
    offsets: Vec<usize>,
    events: Vec<Occurrence>,
}
// The plan is built under one prior reservation. Do not reenter the runtime
// or acquire the configuration lock from PlanSlot::prepare.
fn initialized<T: Clone + Default>(n: usize) -> Result<Vec<T>> {
    let mut v = Vec::new();
    v.try_reserve_exact(n)
        .map_err(|_| Error::capacity("neighborhood"))?;
    v.resize(n, T::default());
    Ok(v)
}
fn records(r: &GraphRecords) -> Result<Vec<Endpoints>> {
    let mut pairs = initialized::<Endpoints>(r.edges.members().len())?;
    for (i, c) in r.incidences.iter().enumerate() {
        let edge = r.edges.position(&c.edge)?;
        let side = index::position(c.position, 2)?;
        pairs[edge].vertices[side] = r.vertices.position(&c.vertex)?;
        pairs[edge].occurrences[side] = i;
    }
    Ok(pairs)
}
enum Source<'r> {
    Pairs(&'r UnorderedPairs),
    Graph(&'r GraphRecords, &'r Arc<PlanSlot<Plan>>, Traversal),
}
/// A prepared binary relation, ordered by incidence occurrence at each member.
#[doc(hidden)]
pub struct Schedule<'r> {
    vertices: Axis,
    edges: Option<Axis>,
    source: Source<'r>,
}
/// Relations with a defined order of visits for every receiving member.
pub trait Relation<'r> {
    #[doc(hidden)]
    fn schedule(self) -> Result<Schedule<'r>>;
}
impl<'r> Relation<'r> for &'r UnorderedPairs {
    fn schedule(self) -> Result<Schedule<'r>> {
        Ok(Schedule {
            vertices: self.axis.clone(),
            edges: None,
            source: Source::Pairs(self),
        })
    }
}
impl<'r, G: Direction> Relation<'r> for (&'r Graph<G, Binary>, Traversal) {
    fn schedule(self) -> Result<Schedule<'r>> {
        let p = self.0.prepared()?;
        Ok(Schedule {
            vertices: p.vertices.clone(),
            edges: Some(p.edges.clone()),
            source: Source::Graph(self.0.records(), &p.plan, self.1),
        })
    }
}
impl Schedule<'_> {
    fn accepts(&self, pair: &Endpoints, side: usize) -> bool {
        match self.source {
            Source::Pairs(_) | Source::Graph(_, _, Traversal::EITHER) => true,
            Source::Graph(r, _, direction) => {
                let role = r.incidences[pair.occurrences[side]].role;
                matches!(
                    (direction, role),
                    (Traversal::OUTGOING, Endpoint::Tail) | (Traversal::INCOMING, Endpoint::Head)
                )
            }
        }
    }
    fn build(&self, n: usize, visits: usize) -> Result<Plan> {
        let pairs = match self.source {
            Source::Graph(r, _, _) => records(r)?,
            Source::Pairs(p) => {
                let mut pairs = initialized::<Endpoints>(p.pairs.len())?;
                for (entry, &vertices) in pairs.iter_mut().zip(p.pairs.iter()) {
                    entry.vertices = vertices;
                }
                pairs
            }
        };
        // Begin with exclusive ends. Reverse insertion leaves the starts
        // in the same table and preserves the exact original record order.
        let mut offsets = initialized::<usize>(n)?;
        for p in &pairs {
            for v in p.vertices {
                offsets[v] += 1;
            }
        }
        for i in 1..n {
            offsets[i] += offsets[i - 1];
        }
        let mut events = initialized::<Occurrence>(visits)?;
        for i in (0..visits).rev() {
            let (edge, side) = match self.source {
                Source::Graph(r, _, _) => {
                    let c = &r.incidences[i];
                    (r.edges.position(&c.edge)?, c.position - 1)
                }
                Source::Pairs(_) => (i / 2, i % 2),
            };
            let cursor = &mut offsets[pairs[edge].vertices[side]];
            *cursor -= 1;
            events[*cursor] = Occurrence { edge, side };
        }
        Ok(Plan {
            pairs,
            offsets,
            events,
        })
    }
    // Run only after binding the formula and allocating the destination.
    // The kernel takes no nested reservations while the plan is borrowed.
    fn execute(&self, run: impl FnOnce(&Plan) -> Result<()>) -> Result<()> {
        let capacity = || Error::capacity("neighborhood");
        let n = self.vertices.len.checked_add(1).ok_or_else(capacity)?;
        let edges = match self.source {
            Source::Graph(r, slot, _) => {
                if let Some(hit) = slot.current() {
                    return run(&hit.data);
                }
                r.edges.members().len()
            }
            Source::Pairs(p) => p.pairs.len(),
        };
        let visits = edges.checked_mul(2).ok_or_else(capacity)?;
        let bytes = edges
            .checked_mul(size_of::<Endpoints>() + 2 * size_of::<Occurrence>())
            .and_then(|x| x.checked_add(n.checked_mul(size_of::<usize>())?))
            .ok_or_else(capacity)?;
        if let Source::Graph(_, slot, _) = self.source
            && let Some(hit) = slot.prepare(&Runtime::active()?.budget, bytes, 0, || {
                self.build(n, visits).ok()
            })
        {
            return run(&hit.data);
        }
        let _scratch = Claim::workspace::<u8>(bytes)?;
        run(&self.build(n, visits)?)
    }
}

#[derive(Clone, Copy)]
struct Input<D: Domain, T: DType> {
    sum: Scalar<D, T>,
    edge: usize,
    side: usize,
    pair: Endpoints,
    component: usize,
}
type Read<'a, D, T, R> = Arc<dyn Fn(Input<D, T>) -> Result<R> + Send + Sync + 'a>;
/// Typed formula evaluated at one receiver and one occurrence.
#[derive(Clone)]
pub struct Term<'a, D: Domain, T: DType> {
    axes: Vec<Axis>,
    expr: Result<Read<'a, D, T, Scalar<D, T>>>,
}
/// A conditional that evaluates only the selected expression.
pub struct Predicate<'a, D: Domain, T: DType>(Result<Read<'a, D, T, bool>>);
/// Names the receiving occurrence even when the two vertices coincide.
pub struct Side<D: Domain, T: DType>(std::marker::PhantomData<(D, T)>);
/// Formula bindings for fixed endpoints, receivers, neighbors and edge fields.
pub struct Visit<D: Domain, T: DType> {
    vertices: Axis,
    edges: Option<Axis>,
    marker: std::marker::PhantomData<(D, T)>,
}
#[derive(Clone, Copy)]
enum Field {
    Receiver,
    Neighbor,
    Endpoint(usize),
    Edge,
}
impl<D: Domain, T: DType> Visit<D, T> {
    fn new(vertices: Axis, edges: Option<Axis>) -> Self {
        Self {
            vertices,
            edges,
            marker: Default::default(),
        }
    }
    fn field<'a, M: MemberType<D = D, T = T>, const K: usize, B: TensorSource<D, T, K>>(
        &self,
        field: Field,
        f: &'a Family<M, K, B>,
    ) -> Term<'a, D, T> {
        let view = f.as_tensor();
        let axes = view.plan.axes.get(1..).unwrap_or_default().to_vec();
        let bind = || -> Result<Read<'a, D, T, Scalar<D, T>>> {
            if M::ROLES.len() + 1 != K {
                return Err(mismatch("one membership axis per neighborhood field"));
            }
            let axis = match field {
                Field::Edge => self
                    .edges
                    .as_ref()
                    .ok_or_else(|| mismatch("bare pairs have no edge identity"))?,
                Field::Endpoint(i) if !(1..=2).contains(&i) => {
                    return Err(mismatch("expected endpoint 1 or 2"));
                }
                _ => &self.vertices,
            };
            let map = axis.shared_pair(&view.plan.axes[0])?;
            let stride = length(&axes)?;
            Ok(Arc::new(move |v: Input<D, T>| {
                let i = match field {
                    Field::Receiver => v.pair.vertices[v.side],
                    Field::Neighbor => v.pair.vertices[1 - v.side],
                    Field::Endpoint(p) => v.pair.vertices[p - 1],
                    Field::Edge => v.edge,
                };
                Ok(view.get(
                    map.as_ref().map_or(i, |m| m[i]) * stride
                        + if stride == 1 { 0 } else { v.component },
                ))
            }))
        };
        let expr = bind();
        Term { axes, expr }
    }
    /// Value at the receiving member.
    pub fn receiver_value<
        'a,
        M: MemberType<D = D, T = T>,
        const K: usize,
        B: TensorSource<D, T, K>,
    >(
        &self,
        f: &'a Family<M, K, B>,
    ) -> Term<'a, D, T> {
        self.field(Field::Receiver, f)
    }
    /// Value at the other occurrence of this pair.
    pub fn neighbor_value<
        'a,
        M: MemberType<D = D, T = T>,
        const K: usize,
        B: TensorSource<D, T, K>,
    >(
        &self,
        f: &'a Family<M, K, B>,
    ) -> Term<'a, D, T> {
        self.field(Field::Neighbor, f)
    }
    /// Field read by edge identity.
    pub fn edge_value<'a, M: MemberType<D = D, T = T>, const K: usize, B: TensorSource<D, T, K>>(
        &self,
        f: &'a Family<M, K, B>,
    ) -> Term<'a, D, T> {
        self.field(Field::Edge, f)
    }
    /// Read by fixed endpoint position, independent of traversal.
    pub fn endpoint_value<
        'a,
        M: MemberType<D = D, T = T>,
        const K: usize,
        B: TensorSource<D, T, K>,
    >(
        &self,
        p: Coordinate<'_>,
        f: &'a Family<M, K, B>,
    ) -> Term<'a, D, T> {
        self.field(
            Field::Endpoint(match p {
                Position(i) => i,
                _ => 0,
            }),
            f,
        )
    }
    /// One-based endpoint receiving this update.
    pub fn receiver_endpoint_position(&self) -> Side<D, T> {
        Side(Default::default())
    }
}
impl<D: Domain, T: DType> Side<D, T> {
    /// Compare to a declared endpoint position.
    pub fn equal(self, p: &Coordinate<'_>) -> Predicate<'static, D, T> {
        let Position(k @ 1..=2) = *p else {
            return Predicate(Err(mismatch("invalid endpoint")));
        };
        Predicate(Ok(Arc::new(move |v| Ok(v.side + 1 == k))))
    }
}
impl<'a, D: Domain, T: DType> From<&Term<'a, D, T>> for Term<'a, D, T> {
    fn from(v: &Term<'a, D, T>) -> Self {
        v.clone()
    }
}
impl<D: Domain, T: DType> From<&Scalar<D, T>> for Term<'_, D, T> {
    fn from(v: &Scalar<D, T>) -> Self {
        let x = *v;
        Self {
            axes: vec![],
            expr: Ok(Arc::new(move |_| Ok(x))),
        }
    }
}
fn align(left: &[Axis], right: &[Axis], policy: Pairing) -> Result<Option<Vec<usize>>> {
    if left.len() != right.len() {
        return Err(mismatch("term order"));
    }
    if policy.is_aligned() && left == right {
        return Ok(None);
    }
    macro_rules! axes {
        ($n:literal) => {{
            let a: [Axis; $n] = std::array::from_fn(|i| left[i].clone());
            let b: [Axis; $n] = std::array::from_fn(|i| right[i].clone());
            let pairing = tensor::Alignment::new(&a, &b, policy)?;
            Ok(Some(
                (0..length(left)?)
                    .map(|i| pairing.offset(&a, &b, i))
                    .collect(),
            ))
        }};
    }
    match left.len() {
        0 => axes!(0),
        1 => axes!(1),
        2 => axes!(2),
        _ => Err(mismatch("unknown member order")),
    }
}
impl<'a, D: Domain, T: DType> Term<'a, D, T> {
    fn combine(&self, rhs: Self, op: Op, pairing: Option<Pairing>) -> Self {
        let axes = self.axes.clone();
        let prepare = || -> Result<Read<'a, D, T, Scalar<D, T>>> {
            let lhs = self.expr.clone()?;
            let other = rhs.expr?;
            let map = if let Some(pairing) = pairing {
                align(&axes, &rhs.axes, pairing)?
            } else if !rhs.axes.is_empty()
                || !axes.is_empty() && matches!(op, Op::Add | Op::Subtract)
            {
                return Err(mismatch("expected scalar operand"));
            } else {
                None
            };
            Ok(Arc::new(move |v: Input<D, T>| {
                let x = lhs(v)?;
                let y = other(Input {
                    component: map.as_ref().map_or(v.component, |m| m[v.component]),
                    ..v
                })?;
                x.binary(op, y)
            }))
        };
        let expr = prepare();
        Self { axes, expr }
    }
    /// Add scalar expressions in the declared dtype.
    pub fn scalar_addition(&self, x: impl Into<Self>) -> Self {
        self.combine(x.into(), Op::Add, None)
    }
    /// Direct scalar subtraction, including the minimum signed value.
    pub fn scalar_subtraction(&self, x: impl Into<Self>) -> Self {
        self.combine(x.into(), Op::Subtract, None)
    }
    /// Multiply by a scalar, rounding before the next operation.
    pub fn scalar_multiplication(&self, x: impl Into<Self>) -> Self {
        self.combine(x.into(), Op::Multiply, None)
    }
    /// Divide by a checked scalar.
    pub fn scalar_division(&self, x: impl Into<Self>) -> Self {
        self.combine(x.into(), Op::Divide, None)
    }
    /// Add paired components.
    pub fn componentwise_addition(&self, x: impl Into<Self>, pairing: Pairing) -> Self {
        self.combine(x.into(), Op::Add, Some(pairing))
    }
    /// Subtract paired components.
    pub fn componentwise_subtraction(&self, x: impl Into<Self>, pairing: Pairing) -> Self {
        self.combine(x.into(), Op::Subtract, Some(pairing))
    }
    /// Test whether the current scalar is finite.
    pub fn is_finite(&self) -> Predicate<'a, D, T> {
        if !self.axes.is_empty() {
            return Predicate(Err(mismatch("scalar predicate required")));
        }
        Predicate(
            self.expr
                .clone()
                .map(|expr| Arc::new(move |v| Ok(expr(v)?.is_finite())) as Read<'a, D, T, bool>),
        )
    }
}
impl<'a, D: Domain, T: DType> Predicate<'a, D, T> {
    /// Validate both branches. Evaluate only the chosen expression.
    pub fn choose<'b>(
        self,
        yes: impl Into<Term<'b, D, T>>,
        no: impl Into<Term<'b, D, T>>,
    ) -> Term<'b, D, T>
    where
        'a: 'b,
    {
        let (y, n) = (yes.into(), no.into());
        let expr = (|| -> Result<Read<'b, D, T, Scalar<D, T>>> {
            let cond = self.0?;
            let map = align(&y.axes, &n.axes, Pairing::ALIGNED)?;
            let a = y.expr?;
            let b = n.expr?;
            Ok(Arc::new(move |v: Input<D, T>| {
                if cond(v)? {
                    a(v)
                } else {
                    b(Input {
                        component: map.as_ref().map_or(v.component, |m| m[v.component]),
                        ..v
                    })
                }
            }))
        })();
        Term { axes: y.axes, expr }
    }
}

type Number<M> = Scalar<<M as MemberType>::D, <M as MemberType>::T>;
type Formula<'a, M> = Term<'a, <M as MemberType>::D, <M as MemberType>::T>;
type Symbols<M> = Visit<<M as MemberType>::D, <M as MemberType>::T>;
impl<M: MemberType, const N: usize, S: Slot<Family<M, N>>> Calculation<Family<M, N>, S> {
    /// Apply a left fold per member, in relation order, starting from its current value.
    pub fn ordered_neighborhood_reduction<'a, 'r>(
        self,
        relation: impl Relation<'r>,
        build: impl FnOnce(Formula<'a, M>, Symbols<M>) -> Formula<'a, M>,
    ) -> Result<Calculation<Family<M, N>, S::Next>> {
        const OP: &str = "ordered_neighborhood_reduction";
        self.step(Route::Host(OP), |owner| {
            let t = &owner.data;
            t.observed(OP, || {
                if N != M::ROLES.len() + 1 {
                    return Err(mismatch("one membership axis required"));
                }
                let schedule = relation.schedule()?;
                let members = t.axes[0].shared_pair(&schedule.vertices)?;
                let initial = Term {
                    axes: t.axes[1..].to_vec(),
                    expr: Ok(Arc::new(|v| Ok(v.sum))),
                };
                let term = build(
                    initial,
                    Visit::new(schedule.vertices.clone(), schedule.edges.clone()),
                );
                let expr = term.expr?;
                let map = align(&t.axes[1..], &term.axes, Pairing::ALIGNED)?;
                let stride = length(&t.axes[1..])?;
                let mut values = Allocation::output(t.storage.len)?;
                schedule.execute(|plan| {
                    cpu::blocks(&mut values, 512, 32, |start, chunk| {
                        for (k, out) in chunk.iter_mut().enumerate() {
                            let i = start + k;
                            let g = members.as_ref().map_or(i / stride, |m| m[i / stride]);
                            let component = map.as_ref().map_or(i % stride, |m| m[i % stride]);
                            let mut sum = t.storage.get(i);
                            let range = plan.offsets[g]..plan.offsets[g + 1];
                            for (ordinal, &Occurrence { edge, side }) in plan.events[range]
                                .iter()
                                .filter(|v| schedule.accepts(&plan.pairs[v.edge], v.side))
                                .enumerate()
                            {
                                let pair = plan.pairs[edge];
                                sum = expr(Input {
                                    sum,
                                    edge,
                                    side,
                                    pair,
                                    component,
                                })
                                .map_err(|mut e| {
                                    e.detail.push_str(&format!(
                                        ", visit {} at endpoint {}",
                                        ordinal + 1,
                                        side + 1
                                    ));
                                    if let Source::Graph(r, _, _) = schedule.source {
                                        let from = &r.incidences[pair.occurrences[side]];
                                        let to = &r.incidences[pair.occurrences[1 - side]];
                                        e.detail.push_str(&format!(
                                            ", edge {:?}, incidences {:?} and {:?}",
                                            from.edge, from.index, to.index
                                        ))
                                    }
                                    e.at(coords(&t.axes, i).to_vec()).during(OP)
                                })?;
                            }
                            *out = sum;
                        }
                        Ok(())
                    })
                })?;
                Ok(owner.inherited(Tensor {
                    axes: t.axes.clone(),
                    lineage: t.lineage.clone(),
                    storage: Storage::allocated(t.identity(S::SAME), values),
                }))
            })
        })
    }
}
impl<G: Direction> Calculation<Graph<G, Binary>, &Graph<G, Binary>> {
    /// Evaluate one independent result for every edge in declared edge order.
    pub fn map_edges<'a, M: MemberType, const N: usize>(
        self,
        build: impl FnOnce(Symbols<M>) -> Formula<'a, M>,
    ) -> Result<Output<Family<M, N>>> {
        const OP: &str = "map_edges";
        let _scope = self.enter(Route::Host(OP))?;
        let r = self.slot.records();
        runtime::run(
            OP,
            Some(self.slot.id.observe()),
            M::T::NAME,
            r.edges.members().len(),
            || {
                let prepared = self.slot.prepared()?;
                let edges = prepared.edges.clone();
                let term = build(Visit::new(prepared.vertices.clone(), Some(edges.clone())));
                let expr = term.expr?;
                if N != 1 + M::ROLES.len() || term.axes.len() != M::ROLES.len() {
                    return Err(mismatch("edge member order"));
                }
                let stride = length(&term.axes)?;
                let axes: [Axis; N] = std::array::from_fn(|i| {
                    if i == 0 {
                        edges.clone()
                    } else {
                        term.axes[i - 1].clone()
                    }
                });
                let mut values = Allocation::output(length(&axes)?)?;
                let hit = prepared.plan.current();
                let _scratch;
                let entries;
                let pairs = if let Some(plan) = &hit {
                    &plan.data.pairs
                } else {
                    _scratch = Claim::workspace::<Endpoints>(edges.len)?;
                    entries = records(r)?;
                    &entries
                };
                cpu::blocks(&mut values, 512, 16, |start, chunk| {
                    for (j, x) in chunk.iter_mut().enumerate() {
                        let p = start + j;
                        let edge = p / stride;
                        *x = expr(Input {
                            sum: Number::<M>::zero(),
                            edge,
                            side: 0,
                            pair: pairs[edge],
                            component: p % stride,
                        })
                        .map_err(|mut e| {
                            e.detail
                                .push_str(&format!(", edge {:?}", r.edges.members()[edge]));
                            e.at(coords(&axes, p).to_vec()).during(OP)
                        })?;
                    }
                    Ok(())
                })?;
                Ok(Output::ready(Family::wrap(Tensor {
                    axes,
                    lineage: None,
                    storage: Storage::allocated(Owner::fresh(), values),
                })))
            },
        )
    }
}
