__kernel void forward_dot(__global const float* weights,
                          __global const float* input,
                          __global float* z_out,
                          const float bias,
                          __local float* scratch,
                          const uint n)
{
    const size_t gid = get_global_id(0);
    const size_t lid = get_local_id(0);
    const size_t lsize = get_local_size(0);

    float acc = 0.0f;
    for (size_t i = gid; i < n; i += get_global_size(0)) {
        acc += weights[i] * input[i];
    }
    scratch[lid] = acc;
    barrier(CLK_LOCAL_MEM_FENCE);

    for (size_t offset = lsize >> 1; offset > 0; offset >>= 1) {
        if (lid < offset) {
            scratch[lid] += scratch[lid + offset];
        }
        barrier(CLK_LOCAL_MEM_FENCE);
    }

    if (lid == 0) {
        z_out[0] = scratch[0] + bias;
    }
}
