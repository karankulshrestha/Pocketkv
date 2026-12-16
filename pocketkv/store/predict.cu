// One CTA per candidate. Each warp computes one head's upper bound, then
// the first warp takes the maximum. Inputs are raw BF16 bits, sums are FP32.
__device__ float bf(unsigned short x) { return __uint_as_float(unsigned(x) << 16); }

extern "C" __global__ void score(const unsigned short *q, const unsigned short *low,
                                const unsigned short *high, float *out,
                                int heads, int kv, int stride, int dim) {
    int lane = threadIdx.x % 32, head = threadIdx.x / 32;
    int b = blockIdx.y, block = blockIdx.x;
    int base = ((b * kv + head / (heads / kv)) * stride + block) * dim;
    float total = 0.f;
    for (int d = lane; d < dim; d += 32) {
        float query = bf(q[(b * heads + head) * dim + d]);
        total += query * bf(query < 0.f ? low[base + d] : high[base + d]);
    }
    for (int i = 16; i; i /= 2) total += __shfl_down_sync(0xffffffff, total, i);
    __shared__ float dots[32];
    if (!lane) dots[head] = total;
    __syncthreads();
    if (head == 0) {
        float best = lane < heads ? dots[lane] : -3.402823466e38f;
        for (int i = 16; i; i /= 2) best = fmaxf(best, __shfl_down_sync(0xffffffff, best, i));
        if (!lane) out[b * gridDim.x + block] = best;
    }
}
