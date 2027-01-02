//! Count heap operations only on the host calling thread.
use std::{
    alloc::{GlobalAlloc, Layout, System},
    cell::Cell,
};
struct Counting;
#[global_allocator]
static ALLOCATOR: Counting = Counting;
thread_local! {
    // Use a const, destructor-free cell so the counter cannot allocate recursively.
    static SIZE: Cell<Option<usize>> = const { Cell::new(None) };
    static CALLS: Cell<Option<usize>> = const { Cell::new(None) };
}

fn count(bytes: usize) {
    if SIZE.get().is_some_and(|n| n != bytes) {
        return;
    }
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
        count(layout.size());
        unsafe { System.alloc(layout) }
    }
    unsafe fn alloc_zeroed(&self, layout: Layout) -> *mut u8 {
        count(layout.size());
        unsafe { System.alloc_zeroed(layout) }
    }
    unsafe fn realloc(&self, ptr: *mut u8, layout: Layout, n: usize) -> *mut u8 {
        count(n);
        unsafe { System.realloc(ptr, layout, n) }
    }
    unsafe fn dealloc(&self, ptr: *mut u8, layout: Layout) {
        count(0);
        unsafe { System.dealloc(ptr, layout) }
    }
}

pub fn no_heap<R>(work: impl FnOnce() -> R) -> R {
    CALLS.set(Some(0));
    let result = std::hint::black_box(work());
    assert_eq!(CALLS.replace(None), Some(0));
    result
}

#[allow(dead_code)]
pub fn no_allocation_of_size<R>(size: usize, work: impl FnOnce() -> R) -> R {
    SIZE.set(Some(size));
    let result = no_heap(work);
    SIZE.set(None);
    result
}
