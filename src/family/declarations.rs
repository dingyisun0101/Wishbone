//! A sparse table per family, keyed by canonical member position. Views retain
//! the mapping into their parent. No state is attached to numerical storage.
use super::*;
use crate::{Property, objects::check, selection::Plan};
use std::{
    collections::BTreeMap,
    sync::{Arc, Mutex},
};

type Table = Arc<Mutex<BTreeMap<usize, Property>>>;
#[derive(Debug, Clone)]
struct Parent {
    table: Table,
    position: usize,
    plan: Plan<2>,
}
#[derive(Default, Debug, Clone)]
#[doc(hidden)]
pub struct Declarations(Option<Arc<Binding>>);
#[derive(Debug, Default, Clone)]
struct Binding {
    table: Table,
    indices: Option<Arc<[usize]>>,
    parents: Option<Arc<[Parent]>>,
}
fn matrix<const N: usize>(plan: &Plan<N>, mut i: usize) -> Result<Plan<2>> {
    let mut choices = std::array::from_fn(|_| AxisSelection::ALL);
    for k in (0..N - 2).rev() {
        let n = plan.axes[k].len;
        choices[k] = AxisSelection::fix(i % n + 1);
        i /= n;
    }
    plan.select(Selection(choices), false)
}
fn assign(table: &Table, key: usize, p: Property) {
    let mut map = table.lock().unwrap();
    if p == Property::GENERAL {
        map.remove(&key);
    } else {
        map.insert(key, p);
    }
}
impl Declarations {
    pub(super) fn new<M: MemberType>() -> Self {
        Self((M::ROLES.len() == 2).then(Arc::default))
    }
    fn key(&self, i: usize) -> usize {
        self.0
            .as_ref()
            .and_then(|b| b.indices.as_ref())
            .map_or(i, |s| s[i])
    }
    pub(super) fn get(&self, i: usize) -> Property {
        self.0
            .as_ref()
            .and_then(|t| t.table.lock().unwrap().get(&self.key(i)).copied())
            .unwrap_or(Property::GENERAL)
    }
    pub(crate) fn set(&self, i: usize, p: Property) {
        if let Some(t) = &self.0 {
            assign(&t.table, self.key(i), p)
        }
    }
    pub(crate) fn record(&self) -> Vec<(usize, u8)> {
        let Some(t) = &self.0 else { return vec![] };
        let table = t.table.lock().unwrap();
        if table.is_empty() {
            return vec![];
        }
        match &t.indices {
            None => table.iter().map(|(&i, p)| (i, p.0)).collect(),
            Some(indices) => indices
                .iter()
                .enumerate()
                .filter_map(|(i, k)| table.get(k).map(|p| (i, p.0)))
                .collect(),
        }
    }
    pub(crate) fn selected<const N: usize, const K: usize>(
        &self,
        axes: &[Axis; N],
        mut s: Selection<N>,
    ) -> Result<Self> {
        if self.0.is_none() {
            return Ok(Self::default());
        }
        let mut member_axes = axes.clone();
        for k in N - 2..N {
            member_axes[k] = Axis::build(1, None, None)?;
            s.0[k] = AxisSelection::ALL;
        }
        let plan = Plan::root(&member_axes, None).select::<K>(s, false)?;
        let count = length(&plan.axes)?;
        let indices = (0..count).map(|i| self.key(plan.resolve(i))).collect();
        let mut binding = self.0.as_deref().unwrap().clone();
        binding.indices = Some(indices);
        Ok(Self(Some(Arc::new(binding))))
    }
    pub(crate) fn slice<const N: usize>(&self, source: &Plan<N>, s: Selection<N>) -> Result<Self> {
        let Some(binding) = &self.0 else {
            return Ok(Self::default());
        };
        let selected = self.selected::<N, N>(&source.axes, s.clone())?;
        let inner = Selection([s.0[N - 2].clone(), s.0[N - 1].clone()]);
        if inner.0.iter().all(AxisSelection::is_all) {
            return Ok(selected);
        }
        let mut parents = binding.parents.as_deref().unwrap_or_default().to_vec();
        let local = Table::default();
        for (i, bits) in selected.record() {
            let pos = selected.key(i);
            let relative = self
                .0
                .as_ref()
                .and_then(|b| b.indices.as_ref())
                .map_or(pos, |a| {
                    a.iter().position(|&x| x == pos).expect("subset of source")
                });
            let plan = matrix(source, relative)?;
            let part = plan.select::<2>(inner.clone(), false)?;
            let p = crate::slices::inherited(Property(bits), &plan, &part);
            assign(&local, i, p);
            parents.push(Parent {
                table: binding.table.clone(),
                position: pos,
                plan,
            });
        }
        Ok(Self(Some(Arc::new(Binding {
            table: local,
            parents: (!parents.is_empty()).then(|| parents.into()),
            indices: None,
        }))))
    }
    pub(crate) fn refresh_parents<D: Domain, T: DType>(&self, storage: &Storage<D, T>) {
        for p in self
            .0
            .as_ref()
            .and_then(|b| b.parents.as_deref())
            .unwrap_or_default()
        {
            let Some(active) = p.table.lock().unwrap().get(&p.position).copied() else {
                continue;
            };
            let view = View::from_parts(storage, p.plan.clone());
            assign(
                &p.table,
                p.position,
                check(&view, active, false).expect("fixed paired axes"),
            );
        }
    }
    pub(crate) fn independent(&self) -> Self {
        if self.0.is_none() {
            return Self::default();
        }
        let result = Self(Some(Arc::default()));
        for (i, p) in self.record() {
            result.set(i, Property(p))
        }
        result
    }
    pub(super) fn regroup<const N: usize>(
        &self,
        old: &[Axis; N],
        new: &[Axis; N],
        axis: usize,
    ) -> Self {
        if self.0.is_none() {
            return Self::default();
        }
        let result = Self(Some(Arc::default()));
        for (mut i, p) in self.record() {
            let mut offset = 0;
            let mut stride = 1;
            let mut survives = true;
            for k in (0..N - 2).rev() {
                let mut coord = i % old[k].len;
                i /= old[k].len;
                if k == axis {
                    let index = &old[k].describe().indices.expect("labelled membership")[coord];
                    let Ok(next) = new[k].position(index) else {
                        survives = false;
                        break;
                    };
                    coord = next;
                }
                offset += stride * coord;
                stride *= new[k].len;
            }
            if survives {
                result.set(offset, Property(p))
            }
        }
        result
    }
}

impl<M: MemberType, const N: usize, B: TensorSource<M::D, M::T, N>> Family<M, N, B> {
    pub(crate) fn with_declarations(data: B, declarations: Declarations) -> Self {
        Self {
            data,
            declarations,
            member: PhantomData,
        }
    }
    pub(crate) fn inherited(&self, data: Data<M, N>) -> Family<M, N> {
        let out = Family::with_declarations(data, self.declarations.independent());
        out.refresh_members();
        out
    }
    pub(crate) fn refresh_members(&self) {
        if self.declarations.0.is_none() {
            return;
        }
        let view = self.as_tensor();
        self.declarations.refresh_parents(view.storage);
        self.recheck(&self.declarations.record(), false)
            .expect("fixed member axes");
    }
    pub(crate) fn recheck(&self, entries: &[(usize, u8)], strict: bool) -> Result<()> {
        if entries.is_empty() {
            return Ok(());
        }
        let v = self.as_tensor();
        for &(i, bits) in entries {
            let m = View::from_parts(v.storage, matrix(&v.plan, i)?);
            let active = check(&m, Property(bits), strict)?;
            self.declarations.set(i, active);
        }
        Ok(())
    }
}
