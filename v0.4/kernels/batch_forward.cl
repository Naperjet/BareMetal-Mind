__kernel void batch_forward(__global const float* x,
                            __global const float* wt,
                            __global const float* bias,
                            __global float* y,
                            const uint batch,
                            const uint n,
                            const uint m)
{
    const size_t i = get_global_id(0);
    const size_t j = get_global_id(1);
    if (i >= batch || j >= m) {
        return;
    }

    float acc = bias[j];
    for (uint k = 0; k < n; ++k) {
        acc += x[i * n + k] * wt[k * m + j];
    }
    y[i * m + j] = acc;
}
