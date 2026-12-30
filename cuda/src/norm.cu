// Long Euclidean and Frobenius norms. Each tile records (scale, sum of
// squared ratios), keeping even subnormal contributions until the final
// multiplication. All lanes execute the same shared-memory barriers.
#if !INTEGER && !EXPONENT
// Compare the unsigned exponent fields of absolute values. Reserve the
// all-ones code for NaNs and the next code for infinity, matching hypot.
// Every finite block uses a power of two, so the reciprocal is exact.
constexpr U special=sizeof(W)==4 ? 255 : 2047;
__device__ U magnitude(float x) {
    const U bits=__float_as_uint(x)&0x7fffffffU;
    return (bits>>23)+(bits==0x7f800000U);
}
__device__ U magnitude(double x) {
    const Error bits=__double_as_longlong(x)&0x7fffffffffffffffULL;
    return U(bits>>52)+(bits==0x7ff0000000000000ULL);
}
__device__ W power_of_two(U code) {
    if (code>=special) return W(__uint_as_float(code==special?0x7fc00000U:0x7f800000U));
    // Use the smallest normal scale for both zero and subnormal inputs.
    code=max(1U,code);
    if (sizeof(W)==4) return W(__uint_as_float(code<<23));
    return W(__hiloint2double(int(code<<20),0));
}

// Fold each warp, then the eight warp totals. Every warp combines the same
// totals so all threads can use the result without another memory barrier.
template<bool MAX,class T>
__device__ T combine_lanes(T value, T* work) {
    const U lane=threadIdx.x%32;
    #pragma unroll
    for (U step=16;step;step>>=1) {
        T other=__shfl_down_sync(0xffffffffU,value,step);
        value=MAX ? (other>value?other:value) : value+other;
    }
    if (!lane) work[threadIdx.x/32]=value;
    __syncthreads();
    value=work[lane%8];
    #pragma unroll
    for (U step=4;step;step>>=1) {
        T other=__shfl_down_sync(0xffffffffU,value,step);
        value=MAX ? (other>value?other:value) : value+other;
    }
    return __shfl_sync(0xffffffffU,value,0);
}

__device__ Value normalized(Value x,W norm) {
    x.re/=norm;
#if COMPLEX
    x.im/=norm;
#endif
    return x;
}

// Phase 0 consumes components. Phase 1 combines tile statistics per
// member. Phase 2 divides independent components of long members.
extern "C" __global__ void lengths(const Value* input, Value* output, Error* status,
                                    U groups, U width, U tiles, U unit, U phase) {
    __shared__ U exponents[8];
    __shared__ W sums[8];
    const U lane=threadIdx.x;
    W* stats=reinterpret_cast<W*>(status+1);
    if (phase==2) {
        U p=blockIdx.x*256+lane;
        if (p<groups*width) {
            W d=stats[2*groups*tiles+p/width];
            if (d>0 && isfinite(d)) output[p]=normalized(input[p],d);
        }
        return;
    }
    const U group=phase==0 ? blockIdx.x/tiles : blockIdx.x;
    const U tile=phase==0 ? blockIdx.x%tiles : 0;
    const U start=tile*256+lane;
    const U step=phase==0 ? tiles*256 : 256;
    const U n=phase==0 ? width : tiles;
    const U base=group*width;
    U code=0;
    for (U j=start;j<n;j+=step) {
        if (phase==0) {
            Value x=input[base+j];
            code=max(code,magnitude(x.re));
#if COMPLEX
            code=max(code,magnitude(x.im));
#endif
        } else {
            code=max(code,magnitude(stats[2*(group*tiles+j)]));
        }
    }
    code=combine_lanes<true>(code,exponents);
    const W scale=power_of_two(code);
    W sum=0;
    if (code<special) {
        const W inverse=W(1)/scale;
        for (U j=start;j<n;j+=step) {
            if (phase==0) {
                Value x=input[base+j];
                x.re*=inverse;
                sum+=x.re*x.re;
#if COMPLEX
                x.im*=inverse;
                sum+=x.im*x.im;
#endif
            } else {
                U i=2*(group*tiles+j);
                W r=stats[i]*inverse;
                sum+=stats[i+1]*(r*r);
            }
        }
        sum=combine_lanes<false>(sum,sums);
    }
    if (phase==0 && tiles>1) {
        if (lane==0) {
            stats[2*blockIdx.x]=scale;
            stats[2*blockIdx.x+1]=sum;
        }
        return;
    }
    const W d=isfinite(scale) ? scale*sqrt(sum) : scale;
    if (!unit) {
        if (lane==0) reinterpret_cast<W*>(output)[group]=d;
    } else if (tiles>1) {
        if (lane==0) {
            stats[2*groups*tiles+group]=d;
            if (!(d>0 && isfinite(d))) atomicMin(status,(Error(group)<<8)|5);
        }
    } else if (d>0 && isfinite(d)) {
        for (U j=lane;j<width;j+=256) output[base+j]=normalized(input[base+j],d);
    } else if (lane==0) {
        atomicMin(status,(Error(group)<<8)|5);
    }
}
#endif
