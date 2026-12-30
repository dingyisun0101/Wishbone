// Long Euclidean and Frobenius norms. Each tile records (scale, sum of
// squared ratios), keeping even subnormal contributions until the final
// multiplication. All lanes execute the same shared-memory barriers.
#if !INTEGER && !EXPONENT
__device__ W combine_max(W a, W b) {
    // hypot(infinity, NaN) is infinity, in either order.
    if (isinf(a) || isinf(b)) return isinf(a) ? a : b;
    return isnan(a) ? a : isnan(b) ? b : fmax(a,b);
}

template<bool MAX>
__device__ W combine_lanes(W value, W* work) {
    const U i=threadIdx.x;
    work[i]=value;
    __syncthreads();
    for (U step=128;step;step>>=1) {
        if (i<step) {
            W a=work[i], b=work[i+step];
            work[i]=MAX ? combine_max(a,b) : a+b;
        }
        __syncthreads();
    }
    value=work[0];
    __syncthreads();
    return value;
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
    __shared__ W work[256];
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
    W scale=0;
    for (U j=start;j<n;j+=step) {
        if (phase==0) {
            Value x=input[base+j];
            scale=combine_max(scale,fabs(x.re));
#if COMPLEX
            scale=combine_max(scale,fabs(x.im));
#endif
        } else {
            scale=combine_max(scale,stats[2*(group*tiles+j)]);
        }
    }
    scale=combine_lanes<true>(scale,work);
    W sum=0;
    if (scale>0 && isfinite(scale)) {
        for (U j=start;j<n;j+=step) {
            if (phase==0) {
                Value x=normalized(input[base+j],scale);
                sum+=x.re*x.re;
#if COMPLEX
                sum+=x.im*x.im;
#endif
            } else {
                U i=2*(group*tiles+j);
                W r=stats[i]/scale;
                sum+=stats[i+1]*(r*r);
            }
        }
        sum=combine_lanes<false>(sum,work);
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
