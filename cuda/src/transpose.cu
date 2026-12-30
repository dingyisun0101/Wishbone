// Copy a 32 by 32 input tile through shared memory. Consecutive lanes
// read consecutive components in both directions. One extra column
// separates the row starts when the block reads down a column.
extern "C" __global__ void transpose_tiles(const Value* src, const Value*, Value* dst,
    Error*, U, U, U rows, U cols, U, U op) {
    constexpr U W=32, STEP=8;
    __shared__ Value tile[W][W+1];
    const U horizontal=(cols+W-1)/W, vertical=(rows+W-1)/W;
    const U batch=blockIdx.x/(horizontal*vertical);
    const U r0=((blockIdx.x/horizontal)%vertical)*W;
    const U c0=(blockIdx.x%horizontal)*W;
    const U lane=threadIdx.x%W, warp=threadIdx.x/W;
    src+=batch*rows*cols;
    dst+=batch*rows*cols;
    #pragma unroll
    for (U i=warp; i<W; i+=STEP) {
        if (r0+i<rows && c0+lane<cols) tile[i][lane]=src[(r0+i)*cols+c0+lane];
    }
    __syncthreads();
    #pragma unroll
    for (U i=warp; i<W; i+=STEP) {
        if (c0+i<cols && r0+lane<rows) {
            Value value=tile[lane][i];
            dst[(c0+i)*rows+r0+lane]=op==9?conjv(value):value;
        }
    }
}
