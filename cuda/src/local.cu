// The host checks the shape, program length, scalar width and stack depth.
// All offsets lie in [-extent, extent] and periodic ones are reduced.
extern "C" __global__ void local_formula(const Value* x,const U* code,Value* out,Error* fail,U n){
    const U i=blockIdx.x*blockDim.x+threadIdx.x;
    if(i>=n)return;
#if INTEGER
    Arithmetic ar;
#endif
    const U rank=code[0],preserve=code[1],steps=code[2];
    const U* dims=code+3;
    if(preserve){
        U q=i;
        for(U d=rank;d-->0;){
            const U extent=dims[4*d],pos=q%extent;
            if(dims[4*d+3]==0 && (pos<dims[4*d+1] || pos>=extent-dims[4*d+2])){out[i]=x[i];return;}
            q/=extent;
        }
    }
    const U* pc=dims+4*rank;
    Value stack[16];
    U top=0;
    for(U step=0;step<steps;++step){
        const U op=*pc++;
        if(op==6){
            U index=0,stride=1,q=i;
            bool valid=true;
            for(U d=rank;d-->0;){
                const U extent=dims[4*d];
                long long pos=(long long)(q%extent)+(int)pc[d];
                if(pos<0 || pos>=extent){
                    const U border=dims[4*d+3];
                    if(border==1) pos+=pos<0?(long long)extent:-(long long)extent;
                    else if(border==3) pos=pos<0?0:extent-1;
                    else if(border==4) pos=pos<0?-pos:2LL*extent-2-pos;
                    else if(border==5) pos=pos<0?-1-pos:2LL*extent-1-pos;
                    else {valid=false;break;}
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
#if !INTEGER && !COMPLEX && !EXPONENT && !ENCODED
        }else if(op>=8){
            // RealFunction tags are validated, including arity, on the host.
            const U args=op==24?3:op>=20?2:1;
            top-=args;
            const W a=stack[top].re;
            const W b=args>=2?stack[top+1].re:W(0);
            const W c=args==3?stack[top+2].re:W(0);
            bool invalid=(op==18||op==19||op==21||op==22||op==24)
                ? (isnan(a)||isnan(b)||isnan(c))
                : (!isfinite(a)||!isfinite(b));
            invalid|=(op==8 && a<W(0)) || (op==15 && a<=W(0)) || (op==24 && b>c);
            invalid|=op==23 && ((a==W(0)&&b<=W(0)) || (a<W(0)&&trunc(b)!=b));
            if(invalid){atomicMin(fail,(Error(i)<<8)|5);return;}
            W r;
            switch(op){
                case 8:r=sqrt(a);break;
                case 9:r=fabs(a);break;
                case 10:r=a*a;break;
                case 11:r=floor(a);break;
                case 12:r=ceil(a);break;
                case 13:r=nearbyint(a);break;
                case 14:r=exp(a);break;
                case 15:r=log(a);break;
                case 16:r=sin(a);break;
                case 17:r=cos(a);break;
                case 18:r=nextafter(a,W(__uint_as_float(0x7f800000U)));break;
                case 19:r=nextafter(a,W(__uint_as_float(0xff800000U)));break;
                case 20:r=hypot(a,b);break;
                case 21:r=b<a?b:a;break;
                case 22:r=b>a?b:a;break;
                case 23:r=pow(a,b);break;
                default:r=a<b?b:a>c?c:a;
            }
            stack[top++]=scalar(r);
#endif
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
