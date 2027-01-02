//! Exercise the public loop, including the very first call, with heap traffic counted.
#![cfg(feature = "realtime")]

use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
use wishbone::{
    Category, Reason, Result, discrete::Boundary, prelude::*, realtime::*, runtime::*,
    serialization::*,
};

struct Counting;
#[global_allocator]
static ALLOCATOR: Counting = Counting;
thread_local! {
    // Use a const, destructor-free cell so the counter cannot allocate recursively.
    static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn count() {
    CALLS.with(|slot| {
        if let Some(n) = slot.get() {
            slot.set(Some(n.saturating_add(1)));
        }
    });
}

// SAFETY: the test forwards every block and its unmodified layout to System.
// The thread-local counter never reads or writes the block.
unsafe impl GlobalAlloc for Counting {
    unsafe fn alloc(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count();
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        count();
        unsafe { System.realloc(ptr, layout, n) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count();
        unsafe { System.dealloc(ptr, layout) }
    }
}

fn no_heap<R>(work: impl FnOnce() -> R) -> R {
    CALLS.set(Some(0));
    let result = std::hint::black_box(work());
    assert_eq!(CALLS.replace(None), Some(0));
    result
}

fn axis(n: usize) -> Axis {
    Axis::new(n, None)
}

#[test]
fn prepared_execution() -> Result<()> {
    let rt = Runtime::DEFAULT
        .limit(CPU, threads(1))
        .log_from(NORMAL)
        .collect(TRACE)
        .start()?;
    let live = rt.memory_usage().0;
    arithmetic_and_io(rt)?;
    assert_eq!(rt.memory_usage().0, live);
    formulas()?;
    assert_eq!(rt.memory_usage().0, live);
    rejection()?;
    assert_eq!(rt.memory_usage().0, live);
    Ok(())
}

fn arithmetic_and_io(rt: &Runtime) -> Result<()> {
    let zero = scalar!(Real, F64, 0.);
    let one = scalar!(Real, F64, 1.);
    let two = scalar!(Real, F64, 2.);
    let mut x = Tensor::new([axis(2), axis(2)], Values([two, two, one, zero]))?;
    let id = x.describe().storage.id;
    let snapshot = Dataset::new([("x", &x)], Metadata::new())?.serialize(Purpose::CHECKPOINT)?;
    let mut builds = 0;
    let mut plan = (&mut x).result_in(SAME_OBJ).prepare_realtime()?.map(|s| {
        builds += 1;
        s.scalar_addition(&one).scalar_division(s)
    })?;
    let held = rt.memory_usage().0;
    let before = rt.statistics();
    // An error at the last output must not reveal earlier candidate results.
    assert_eq!(
        no_heap(|| plan.execute()),
        Err(StepError::Arithmetic {
            coordinate: [2, 2],
            reason: Reason::DivisionByZero
        })
    );
    assert_eq!(no_heap(|| plan.read_component(Canonical([1, 1]))), Ok(two));
    assert_eq!(
        no_heap(|| plan.read_component(Canonical([0, 1]))),
        Err(StepError::Position([0, 1]))
    );
    assert_eq!(
        no_heap(|| plan.write_component(Canonical([1, 3]), one)),
        Err(StepError::Position([1, 3]))
    );
    no_heap(|| plan.write_component(Canonical([2, 2]), one)).unwrap();
    no_heap(|| plan.execute()).unwrap();
    assert_eq!(
        plan.read_component(Canonical([1, 1])),
        Ok(scalar!(Real, F64, 1.5))
    );
    for _ in 0..64 {
        no_heap(|| plan.execute()).unwrap();
    }
    assert_eq!(
        no_heap(|| plan.statistics()),
        StepStatistics {
            completed: 65,
            failed: 1,
            busy: 0
        }
    );
    assert_eq!(rt.memory_usage().0, held);
    assert_eq!(rt.statistics().since(&before)?.events().count(), 0);
    assert_eq!(builds, 1);
    plan.finish();
    assert_eq!(x.describe().storage.id, id);
    assert_ne!(x.read_component(Flat(4))?, zero);
    let original = snapshot.deserialize(Roots::ALL, Restore::READ)?;
    assert_eq!(
        original
            .get::<Tensor<Real, F64, 2>>("x")?
            .read_component(Flat(4))?,
        zero
    );

    let inf = scalar!(Real, F64, f64::INFINITY);
    let mut y = Tensor::new([axis(1)], Fill(zero))?;
    let mut p = (&mut y)
        .result_in(SAME_OBJ)
        .prepare_realtime()?
        .map(|x| x.scalar_multiplication(&inf))?;
    assert_eq!(
        no_heap(|| p.execute()),
        Err(StepError::Arithmetic {
            coordinate: [1],
            reason: Reason::UndefinedProduct
        })
    );
    drop(p);
    assert_eq!(y.read_component(Flat(1))?, zero);

    // Preparing another formula holds the sole permit. Re-entry must
    // decline immediately, even though both calls are on the same thread.
    let mut step = (&y)
        .result_in(NEW_OBJ)
        .prepare_realtime()?
        .map(|s| s.scalar_addition(&one))?;
    (&mut y)
        .result_in(SAME_OBJ)
        .prepare_realtime()?
        .map(|s| {
            assert_eq!(no_heap(|| step.execute()), Err(StepError::Busy));
            s
        })?
        .finish();
    assert_eq!(step.statistics().busy, 1);
    assert_eq!(step.read_component(Canonical([1])), Ok(zero));
    no_heap(|| step.execute()).unwrap();
    assert_eq!(step.read_component(Canonical([1])), Ok(one));
    Ok(())
}

fn formulas() -> Result<()> {
    let values = [1., 2., 3., 4., 5., 6.].map(|v| scalar!(Real, F32, v));
    let field = Tensor::new([axis(2), axis(3)], Values(values))?;
    for boundary in [
        Boundary::PRESERVE,
        Boundary::ZERO,
        Boundary::PERIODIC,
        Boundary::CLAMP,
        Boundary::REFLECT_WITHOUT_REPEATING_ENDPOINTS,
        Boundary::REFLECT_WITH_REPEATED_ENDPOINTS,
    ] {
        let rules = [boundary, Boundary::PERIODIC];
        let mut plan = (&field)
            .result_in(NEW_OBJ)
            .prepare_realtime()?
            .stencil(rules, |x| {
                x.offset([-1, 1]).scalar_subtraction(x.offset([1, -1]))
            })?;
        let mut ordinary = (&field).result_in(NEW_OBJ).copy()?.finish();
        for _ in 0..3 {
            no_heap(|| plan.execute()).unwrap();
            (&mut ordinary)
                .result_in(SAME_OBJ)
                .stencil(rules, |x| {
                    x.offset([-1, 1]).scalar_subtraction(x.offset([1, -1]))
                })?
                .finish();
            for i in 1..=2 {
                for j in 1..=3 {
                    let at = Canonical([i, j]);
                    assert_eq!(plan.read_component(at), Ok(ordinary.read_component(at)?));
                }
            }
        }
        assert_ne!(
            plan.finish().describe().storage.id,
            field.describe().storage.id
        );
    }
    assert_eq!(field.read_component(Flat(1))?, values[0]);
    let mut kernel = Tensor::new([axis(3)], Values([values[0], values[1], values[2]]))?;
    let axes = [(2, Boundary::ZERO)];
    let expected = (&field)
        .result_in(NEW_OBJ)
        .convolution(&kernel, axes)?
        .finish();
    let mut plan = (&field)
        .result_in(NEW_OBJ)
        .prepare_realtime()?
        .convolution(&kernel, axes)?;
    kernel.write_component(Flat(1), values[5])?;
    no_heap(|| plan.execute()).unwrap();
    let result = plan.finish();
    for i in 1..=6 {
        assert_eq!(
            result.read_component(Flat(i))?,
            expected.read_component(Flat(i))?
        );
    }

    let z = scalar!(Complex, F64, 1., 2.);
    let input = Tensor::new([axis(1)], Fill(z))?;
    let mut plan = (&input).result_in(NEW_OBJ).prepare_realtime()?.map(|x| {
        x.complex_conjugate()
            .additive_inverse()
            .scalar_multiplication(&z)
    })?;
    no_heap(|| plan.execute()).unwrap();
    assert_eq!(
        plan.finish().read_component(Flat(1))?,
        scalar!(Complex, F64, -5., 0.)
    );

    let empty = Tensor::new([axis(0)], Fill(scalar!(Complex, F32, 0., 1.)))?;
    let mut plan = (&empty).result_in(NEW_OBJ).prepare_realtime()?.map(|x| x)?;
    no_heap(|| plan.execute()).unwrap();
    assert_eq!(
        plan.read_component(Canonical([1])),
        Err(StepError::Position([1]))
    );
    Ok(())
}

fn rejection() -> Result<()> {
    let ints = Tensor::new([axis(2)], Fill(scalar!(Real, I32, 1)))?;
    assert_eq!(
        (&ints)
            .result_in(NEW_OBJ)
            .prepare_realtime()
            .err()
            .unwrap()
            .category,
        Category::Unsupported
    );
    let mut field = Tensor::new([axis(2)], Fill(scalar!(Real, F64, 1.)))?;
    let before = field.describe();
    assert_eq!(
        (&field)
            .result_in(NEW_OBJ)
            .execute_on(GPU)
            .prepare_realtime()
            .err()
            .unwrap()
            .category,
        Category::Unsupported
    );
    assert_eq!(
        (&mut field)
            .result_in(SAME_OBJ)
            .prepare_realtime()?
            .map(|x| x.square_root())
            .err()
            .unwrap()
            .category,
        Category::Unsupported
    );
    assert_eq!(
        (&field)
            .result_in(NEW_OBJ)
            .prepare_realtime()?
            .convolution(&field, [(1, Boundary::ZERO)])
            .err()
            .unwrap()
            .category,
        Category::Shape
    );
    assert_eq!(field.describe().storage.layout, before.storage.layout);
    assert_eq!(field.describe().storage.id, before.storage.id);
    Ok(())
}
