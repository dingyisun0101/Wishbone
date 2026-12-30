// Explicit single rounding inside one real contraction. Retain k order
// regardless of block scheduling. Separate multiply and reduce calls
// still round at their own operation boundaries.
__device__ float accumulate(float a, float b, float c) {
    return __fmaf_rn(a, b, c);
}
__device__ double accumulate(double a, double b, double c) {
    return __fma_rn(a, b, c);
}

// Eight warps share two input tiles. Partial tiles still take both
// barriers. Do not evaluate extra multiply-adds for padding.
extern "C" __global__ void ordered_tiles(const Value* a, const Value* b, Value* out,
    Error*, U, U, U rows, U k, U cols) {
    constexpr U M=32, N=64, K=32;
    __shared__ W left[M][K];
    __shared__ W right[K][N];
    const U horizontal=(cols+N-1)/N, vertical=(rows+M-1)/M;
    const U batch=blockIdx.x/(horizontal*vertical);
    const U r0=((blockIdx.x/horizontal)%vertical)*M;
    const U c0=(blockIdx.x%horizontal)*N;
    const U t=threadIdx.x, warp=t/32, lane=t%32;
    a+=batch*rows*k;
    b+=batch*k*cols;
    out+=batch*rows*cols;
    W acc[M/8][N/32]={};
    for (U base=0; base<k; base+=K) {
        #pragma unroll
        for (U s=0; s<M*K; s+=256) {
            const U r=(t+s)/K, j=(t+s)%K;
            left[r][j]=r0+r<rows && base+j<k ? a[(r0+r)*k+base+j].re : 0;
        }
        #pragma unroll
        for (U s=0; s<K*N; s+=256) {
            const U j=(t+s)/N, c=(t+s)%N;
            right[j][c]=base+j<k && c0+c<cols ? b[(base+j)*cols+c0+c].re : 0;
        }
        __syncthreads();
        #pragma unroll
        for (U j=0; j<K; ++j) {
            if (base+j<k) {
                #pragma unroll
                for (U r=0; r<M/8; ++r) {
                    #pragma unroll
                    for (U c=0; c<N/32; ++c) {
                        acc[r][c]=accumulate(left[warp+r*8][j],right[j][lane+c*32],acc[r][c]);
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
            if (row<rows && col<cols) out[row*cols+col].re=acc[r][c];
        }
    }
}
