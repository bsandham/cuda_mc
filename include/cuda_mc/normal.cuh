#pragma once

#include "sobol.cuh"

namespace cuda_mc {

__device__ inline float2 normal_pair(uint2 w) {
    // Centre the 23-bit cells and fold the phase into [-pi/2, pi/2].
    const float u = (w.x >> 9) * 0x1p-23f + 0x1p-24f;
    const int cells = static_cast<int>((w.y >> 8) & 0x007ffffe);
    const float theta = (0x003fffff - cells) * (6.2831853071795864f * 0x1p-24f);
    // The hardware log has absolute error near one. Use the first two
    // terms of -2 log(1-d) there to avoid magnifying it in the square root.
    const float d = 1.0f - u;
    const float radius = sqrtf(d < 0x1p-9f ? d * (2.0f + d) : -2.0f * __logf(u));
    float sine, cosine;
    __sincosf(theta, &sine, &cosine);
    const float r = __uint_as_float(__float_as_uint(radius) ^ (w.y & 0x80000000u));
    // Round before the model update, even when that update can fuse.
    return {__fmul_rn(r, sine), __fmul_rn(r, cosine)};
}

// Keep this in path state. Starting another path discards any unused draw.
template<class Source = Sobol<>>
struct NormalStream {
    Source source;
    bool has_spare;
    float spare;

    __device__ static NormalStream start(std::uint64_t seed, unsigned id, unsigned first_pair = 0) {
        return {Source::start(seed, id, first_pair), false, 0};
    }

    __device__ float next() {
        if (has_spare) {
            has_spare = false;
            return spare;
        }
        const float2 z = normal_pair(source.next());
        spare = z.y;
        has_spare = true;
        return z.x;
    }
};

} // namespace cuda_mc
