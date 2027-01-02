// Explicit single rounding inside one contraction. Retain k order
// regardless of block scheduling. Separate multiply and reduce calls
// still round at their own operation boundaries.
__device__ float accumulate(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
__device__ double accumulate(double a, double b, double c) {
    return __fma_rn(a, b, c);
}

__device__ Value multiply_add(Value a, Value b, Value c) {
    c.re = accumulate(a.re, b.re, c.re);
#if COMPLEX
    c.re = accumulate(-a.im, b.im, c.re);
    c.im = accumulate(a.re, b.im, c.im);
    c.im = accumulate(a.im, b.re, c.im);
#endif
    return c;
}

// Keep the same separate multiply and add operations as the generic
// matrix-vector path. Compilation disables contraction. The host limits
// k to 16..64 and validates n*k before launch.
// Store each row once on the device and, when available, on a
// mapped host page. Both copies are complete at stream synchronization.
extern "C" __global__ void ordered_vectors(const Value* a, const Value* b,
    Value* out, Value* host, U n, U, U rows, U k) {
    const U i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n) return;
    a += i * k;
    b += (i / rows) * k;
    Value sum = scalar(0);
    U j = 0;
    for (; j + 8 <= k; j += 8) {
        #pragma unroll
        for (U t = 0; t < 8; ++t)
            sum = add(sum, mul(a[j+t], b[j+t]));
    }
    for (; j < k; ++j)
        sum = add(sum, mul(a[j], b[j]));
    out[i] = sum;
    if (host) host[i] = sum;
}

// Eight warps share two input tiles. Partial tiles still take both
// barriers. Do not evaluate extra multiply-adds for padding.
extern "C" __global__ void ordered_tiles(const Value* a, const Value* b, Value* out,
    Error*, U, U, U rows, U k, U cols) {
    constexpr U M=32, N=64, K=COMPLEX ? 16 : 32;
    __shared__ Value left[M][K];
    __shared__ Value right[K][N];
    const U horizontal=(cols+N-1)/N, vertical=(rows+M-1)/M;
    const U batch=blockIdx.x/(horizontal*vertical);
    const U r0=((blockIdx.x/horizontal)%vertical)*M;
    const U c0=(blockIdx.x%horizontal)*N;
    const U t=threadIdx.x, warp=t/32, lane=t%32;
    a+=batch*rows*k;
    b+=batch*k*cols;
    out+=batch*rows*cols;
    Value acc[M/8][N/32]={};
    for (U base=0; base<k; base+=K) {
        #pragma unroll
        for (U s=0; s<M*K; s+=256) {
            const U r=(t+s)/K, j=(t+s)%K;
            left[r][j]=r0+r<rows && base+j<k ? a[(r0+r)*k+base+j] : Value{};
        }
        #pragma unroll
        for (U s=0; s<K*N; s+=256) {
            const U j=(t+s)/N, c=(t+s)%N;
            right[j][c]=base+j<k && c0+c<cols ? b[(base+j)*cols+c0+c] : Value{};
        }
        __syncthreads();
        #pragma unroll
        for (U j=0; j<K; ++j) {
            if (base+j<k) {
                #pragma unroll
                for (U r=0; r<M/8; ++r) {
                    #pragma unroll
                    for (U c=0; c<N/32; ++c) {
                        acc[r][c]=multiply_add(left[warp+r*8][j],right[j][lane+c*32],acc[r][c]);
                    }
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (U r=0; r<M/8; ++r) {
        #pragma unroll
        for (U c=0; c<N/32; ++c) {
            const U row=r0+warp+r*8, col=c0+lane+c*32;
            if (row<rows && col<cols) out[row*cols+col]=acc[r][c];
        }
    }
}
