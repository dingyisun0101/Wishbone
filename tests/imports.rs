//! External consumer of the public namespaces. Local error names must coexist.
use wishbone::{
    discrete::*, geometry::*, graph::*, prelude::*, random::*, runtime::*, serialization::*,
    statistics::*,
};
use wishbone::{graph::projection::Projection, serialization::region::Parts, storage::Storage};

struct Error;
type Result<T> = std::result::Result<T, Error>;

#[test]
fn subjects_coexist() -> wishbone::Result<()> {
    use wishbone::{analysis, graph, spatial};
    let _ = analysis::Direction::Inverse;
    fn directed<D: graph::Direction>() {}
    directed::<graph::Directed>();
    let _ = analysis::Variance::Sample;
    let _ = random::Variance(scalar!(Real, F64, 1.0));
    let _: Option<spatial::Cartesian<F64, 3>> = None;
    let _ = random::Cartesian(random::Word, random::Word);
    let _: Result<()> = Ok(());
    let _: Option<(Projection, Parts)> = None;
    let _: Option<Graph<Directed, Binary>> = None;
    let _: Option<Snapshot> = None;
    let _: Option<(CountedAssignment<U32, 1>, Compression)> = None;
    let _: Option<(UnorderedPairs, RandomStream)> = None;
    let _: Option<Storage<Real, F32>> = None;
    Runtime::DEFAULT.execute_on(CPU).start()?;
    let x = scalar!(Real, F64, 2.0);
    let a = Tensor::new([Axis::new(2, None)], Fill(x))?;
    let b = (&a)
        .result_in(NEW_OBJ)
        .stencil([Boundary::PERIODIC], |n| n.offset([1]))?
        .finish();
    assert_eq!(b.read_component(Flat(1))?, x);
    Ok(())
}
