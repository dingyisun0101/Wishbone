"""Measure matching dense products with NumPy backed by OpenBLAS.

Run each configuration in a fresh Python process. Requires numpy and
threadpoolctl. The worker setting applies only to this reference process.
"""

import argparse
import json
import os
import statistics
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("case", choices=["dense", "densef32", "complexf32", "complexf64"])
    parser.add_argument("size", choices=["small", "medium", "large"])
    parser.add_argument("workers", type=int)
    parser.add_argument("steps", type=int)
    parser.add_argument("samples", type=int)
    args = parser.parse_args()
    if min(args.workers, args.steps) < 1 or not 3 <= args.samples <= 101:
        parser.error("choose positive workers and steps, and 3 through 101 samples")
    for key in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[key] = str(args.workers)

    import numpy as np
    from threadpoolctl import threadpool_info

    libs = [info for info in threadpool_info() if info["user_api"] == "blas"]
    if (len(libs) != 1 or libs[0]["internal_api"] != "openblas"
            or libs[0]["num_threads"] != args.workers):
        raise RuntimeError(f"OpenBLAS worker count could not be verified: {libs}")
    library = {key: libs[0][key] for key in (
        "version", "architecture", "threading_layer", "num_threads"
    )}
    m = {"small": 5, "medium": 128, "large": 384}[args.size]
    k, n = m + 1, m + 3
    dtype = {"dense": np.float64, "densef32": np.float32,
             "complexf32": np.complex64, "complexf64": np.complex128}[args.case]

    def components(rows, cols):
        # Same five values and logical positions as the Rust harness.
        i = np.arange(rows * cols).reshape(rows, cols)
        index = (i * 17 ^ (i // 7) ^ (i // 31)) % 5
        re = np.array([-2, -1, 0, 1, 2], dtype=np.int32)[index]
        im = np.array([1, -2, 2, 0, -1], dtype=np.int32)[index]
        return re, im

    def prepare(rows, cols):
        re, im = components(rows, cols)
        x = re.astype(dtype)
        if np.iscomplexobj(x):
            x.imag = im
        return x

    # Integer arithmetic checks both components without a floating BLAS call.
    a, b = components(m, k)
    c, d = components(k, n)
    expected = a @ c
    if args.case.startswith("complex"):
        expected = (expected - b @ d) + 1j * (a @ d + b @ c)

    def check(value):
        if value.dtype != dtype or not np.array_equal(value, expected):
            raise ArithmeticError("incorrect product")

    samples = []
    now = time.perf_counter_ns
    for _ in range(args.samples):
        start = now()
        left, right = prepare(m, k), prepare(k, n)
        setup = now() - start
        start = now()
        first = left @ right
        latency = now() - start
        check(first)
        del first
        start = now()
        for _ in range(args.steps - 1):
            left @ right
        result = left @ right
        elapsed = now() - start
        check(result)
        del result, left, right
        samples.append(dict(setup_ns=setup, first_ns=latency, recurring_ns=elapsed))
    print(json.dumps(dict(case=args.case, size=args.size, shape=[m, k, n],
                          dtype=np.dtype(dtype).name, workers=args.workers,
                          numpy=np.__version__, openblas=library,
                          steps=args.steps, samples=samples,
                          median_recurring_ns=statistics.median(
                              s["recurring_ns"] for s in samples))))


if __name__ == "__main__":
    main()
