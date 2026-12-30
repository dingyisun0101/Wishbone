// Flat inputs never need an index descriptor. Both entry points use
// the same binary tree and contraction order.
__device__ __forceinline__ void reduction_tree(const Value* a,const Value* b,Value* out,
    Error* fail,U rows,U k,U cols,U op,const Axes* axes) {
    // A logical group always uses the same tiles, lanes and binary tree.
    // Each tile writes a distinct partial. A second launch combines those
    // partials in order, independent of which block completed first.
    if (op==112 || op==113 || op==312 || op==313) {
        extreme(a,out,fail,k,cols,op,axes);
        return;
    }
    if (op==110 || op==111 || op==125 || (op>=116 && op<=118)) {
        __shared__ Value partial[256];
        const U lane=threadIdx.x, group=blockIdx.x/cols, tile=blockIdx.x%cols;
        const U first=tile*256+lane;
        Value v=scalar(0);
        for(U j=first;j<k;j+=cols*256) {
            const U p=op==125?j*rows+group:tree_position(axes,group,j,k);
            Value x=a[p];
            if(op>=116 && op<=118){
                const Value y=b[p];
                x=mul(op==117?conjv(x):x,op==118?conjv(y):y);
            }
            if (op==111) v=j==first?x:mul(v,x);
            else v=add(v,x);
        }
        partial[lane]=v;
        __syncthreads();
        for (U step=128;step!=0;step>>=1) {
            if (lane<step) {
                if (op!=111) partial[lane]=add(partial[lane],partial[lane+step]);
                else if (first+step<k) partial[lane]=mul(partial[lane],partial[lane+step]);
            }
            __syncthreads();
        }
        if(lane==0) out[blockIdx.x]=partial[0];
        return;
    }
}

extern "C" __global__ void mapped_tree(const Value* a,const Value* b,Value* out,
    Error* fail,U,U,U rows,U k,U cols,U op,const Axes axes) {
    reduction_tree(a,b,out,fail,rows,k,cols,op,&axes);
}

// A short mapped reduction fits in a single thread. Each complete run
// advances by step. A gap contributes only when its period expires.
template<int KIND>
__device__ __forceinline__ Value serial_axis(const Value* a,Error* fail,U i,U k,const Axes& axes) {
    const Counter& c=axes.term;
    const U base=offset(axes.group,i);
    U p=base, next=c.gaps[0][0], outer=c.gaps[1][0];
    Value v=scalar(KIND==11?1:0);
    for (U j=0;j<k;j++) {
        const Value x=a[p];
        if(KIND==10) v=add(v,x);
        else if(KIND==11) v=mul(v,x);
        else if(!j) v=x;
        else if(isnan(x.re)||isnan(v.re)) {
            atomicMin(fail,(Error(p)<<8)|4);
            return v;
        }else if(KIND==12?x.re<v.re:x.re>v.re) v=x;
        if (c.gaps[2][0]) {
            p=base+offset(c,j+1);
        } else {
            p+=c.step;
            if(j+1==next) {p+=c.gaps[0][1];next+=c.gaps[0][0];}
            if(j+1==outer) {p+=c.gaps[1][1];outer+=c.gaps[1][0];}
        }
    }
    return v;
}

extern "C" __global__ void mapped_serial(const Value* a,const Value*,Value* out,
    Error* fail,U n,U,U,U k,U,U op,const Axes axes) {
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if (i>=n) return;
    if (op==210) out[i]=serial_axis<10>(a,fail,i,k,axes);
    else if (op==211) out[i]=serial_axis<11>(a,fail,i,k,axes);
    else if (op==212) out[i]=serial_axis<12>(a,fail,i,k,axes);
    else out[i]=serial_axis<13>(a,fail,i,k,axes);
}
