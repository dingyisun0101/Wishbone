//! Copy the same synchronized device region into ordinary and driver-allocated
//! memory. Keep registration, initialization and result checks out of each loop.
use super::super::{Engine, check, devices, dr};
use std::{ffi::c_void, hint::black_box, time::Instant};

struct Host(*mut c_void);
impl Drop for Host {
    fn drop(&mut self) {
        // SAFETY: the one allocation outlives all synchronous transfers.
        unsafe { check(dr::cuMemFreeHost(self.0)).unwrap() }
    }
}

#[test]
#[ignore = "requires CUDA hardware and driver"]
fn compare_downloads() {
    const MAX: usize = 8 << 20;
    let units = devices().unwrap()[0].units;
    let mut engine = Engine::new(0, units * 7 / 10, MAX).unwrap();
    let context = engine.context.clone();
    let _binding = context.bind().unwrap();
    engine.reserve(MAX).unwrap();
    let mut plain = vec![0u8; MAX];
    let mut ptr = std::ptr::null_mut();
    // SAFETY: both host allocations and the device interval have MAX
    // bytes. The context and stream remain valid throughout this test.
    unsafe {
        check(dr::cuMemsetD8Async(
            engine.workspace,
            0xa5,
            MAX,
            engine.stream,
        ))
        .unwrap();
        check(dr::cuStreamSynchronize(engine.stream)).unwrap();
        let start = Instant::now();
        check(dr::cuMemAllocHost_v2(&mut ptr, MAX)).unwrap();
        let host = Host(ptr);
        eprintln!("registered {MAX} bytes in {:?}", start.elapsed());
        for size in [8, 64 << 10, 512 << 10, 1_048_584, MAX] {
            let reps = (128 * 1024 * 1024 / size).clamp(16, 256);
            let mut times = [[0; 3]; 9];
            for (trial, sample) in times.iter_mut().enumerate() {
                for shift in 0..3 {
                    let path = (trial + shift) % 3;
                    let dst = if path == 0 {
                        plain.as_mut_ptr().cast()
                    } else {
                        host.0
                    };
                    std::ptr::write_bytes(dst.cast::<u8>(), 0, size);
                    let start = Instant::now();
                    for _ in 0..reps {
                        check(dr::cuMemcpyDtoH_v2(dst, engine.workspace, size)).unwrap();
                        if path == 2 {
                            std::ptr::copy_nonoverlapping(
                                dst.cast::<u8>(),
                                plain.as_mut_ptr(),
                                size,
                            );
                            black_box(&plain[..size]);
                        }
                    }
                    sample[path] = start.elapsed().as_nanos() / reps as u128;
                    let result = if path == 1 {
                        std::slice::from_raw_parts(host.0.cast::<u8>(), size)
                    } else {
                        &plain[..size]
                    };
                    assert!(result.iter().all(|&b| b == 0xa5));
                }
            }
            let medians: [u128; 3] = std::array::from_fn(|p| {
                let mut row = times.map(|sample| sample[p]);
                row.sort_unstable();
                row[4]
            });
            eprintln!(
                "{size} bytes, nanoseconds per complete copy, ordinary, pinned, staged {medians:?}"
            );
        }
    }
}
