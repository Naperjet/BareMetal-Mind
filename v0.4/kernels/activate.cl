__kernel void activate(__global const float* z,
                       __global float* a,
                       __global float* d,
                       const uint count)
{
    const size_t g = get_global_id(0);
    if (g >= count) {
        return;
    }

    const float s = 1.0f / (1.0f + exp(-z[g]));
    a[g] = s;
    d[g] = s * (1.0f - s);
}
