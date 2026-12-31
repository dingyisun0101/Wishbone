// The host checks the shape, program length, scalar width and stack depth.
// All offsets lie in [-extent, extent] and periodic ones are reduced.
extern "C" __global__ void local_formula(const Value* x,const U* code,Value* out,Error* fail,U n){
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
#if INTEGER
    Arithmetic ar;
#endif
    const U rank=code[0],boundary=code[1],steps=code[2];
    const U* dims=code+3;
    if(boundary==0){
        U q=i;
        for(U d=rank;d-->0;){
            const U extent=dims[3*d],pos=q%extent;
            if(pos<dims[3*d+1] || pos>=extent-dims[3*d+2]){out[i]=x[i];return;}
            q/=extent;
        }
    }
    const U* pc=dims+3*rank;
    Value stack[16];
    U top=0;
    for(U step=0;step<steps;++step){
        const U op=*pc++;
        if(op==6){
            U index=0,stride=1,q=i;
            bool valid=true;
            for(U d=rank;d-->0;){
                const U extent=dims[3*d];
                long long pos=(long long)(q%extent)+(int)pc[d];
                if(pos<0 || pos>=extent){
                    if(boundary!=1){valid=false;break;}
                    pos+=pos<0?(long long)extent:-(long long)extent;
                }
                index+=U(pos)*stride;
                stride*=extent;
                q/=extent;
            }
            pc+=rank;
            stack[top++]=valid?x[index]:scalar(0);
        }else if(op==7){
            Value v;
            for(U j=0;j<sizeof(Value);++j)
                reinterpret_cast<unsigned char*>(&v)[j]=reinterpret_cast<const unsigned char*>(pc)[j];
            pc+=(sizeof(Value)+3)/4;
            stack[top++]=v;
        }else if(op>=4){
            Value v=stack[top-1];
            stack[top-1]=op==4?neg(v):conjv(v);
        }else{
            Value b=stack[--top],a=stack[top-1];
#if !INTEGER
            U reason=domain_failure(op,a,b);
            if(reason){atomicMin(fail,(Error(i)<<8)|reason);return;}
#endif
            stack[top-1]=op==0?add(a,b):op==1?sub(a,b):op==2?mul(a,b):divide(a,b);
        }
#if INTEGER
        if(ar.code){atomicMin(fail,(Error(i)<<8)|ar.code);return;}
#endif
    }
    out[i]=stack[0];
}
