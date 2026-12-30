// Store the winning original position alongside the value. Comparisons
// retain the first signed zero on ties, even across strided tile walks.
__device__ bool earlier(W x, U i, W y, U j, bool minimum) {
    return i != ~0u && (j == ~0u || (minimum ? x < y : x > y) || (x == y && i < j));
}
__device__ void extreme(const Value* a, Value* out, Error* fail, U k, U tiles, U op) {
    const bool finish = op >= 300, minimum = op == 112 || op == 312;
    const U group = finish ? blockIdx.x : blockIdx.x / tiles;
    const U tile = finish ? 0 : blockIdx.x % tiles, lane = threadIdx.x;
    // The first eight bytes are the arithmetic status, followed by one
    // unsigned position per tile. A one-tile plan needs no position array.
    U* positions = reinterpret_cast<U*>(fail + 1);
    U best = ~0u;
    W value = 0;
    if (finish) {
        if (lane < tiles) {
            best = positions[group * tiles + lane];
            if (best != ~0u) value = a[best].re;
        }
    } else {
        for (U j = tile * 256 + lane; j < k; j += tiles * 256) {
            const U index = group * k + j;
            const W x = a[index].re;
            if (isnan(x)) {
                // The first entry seeds the extremum. If it is unordered,
                // the first failed comparison occurs at the second entry.
                atomicMin(fail, (Error(index + (j == 0)) << 8) | 4);
            } else if (earlier(x, index, value, best, minimum)) {
                best = index;
                value = x;
            }
        }
    }
    __shared__ U winners[8];
    __shared__ W values[8];
    for (U pass = 0; pass < 2; ++pass) {
        for (U d = 16; d; d >>= 1) {
            const U index = __shfl_down_sync(0xffffffffu, best, d);
            const W x = __shfl_down_sync(0xffffffffu, value, d);
            if (earlier(x, index, value, best, minimum)) {
                best = index;
                value = x;
            }
        }
        if (pass == 0) {
            if ((lane & 31) == 0) {
                winners[lane >> 5] = best;
                values[lane >> 5] = value;
            }
            __syncthreads();
            if (lane >= 32) return;
            best = lane < 8 ? winners[lane] : ~0u;
            value = lane < 8 ? values[lane] : W(0);
        }
    }
    if (lane == 0) {
        if (finish || tiles == 1) out[group] = scalar(value);
        else positions[blockIdx.x] = best;
    }
}
