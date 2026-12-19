#pragma once

#include "prepare.hpp"
#include <cuda_runtime.h>

namespace cuda_mc::detail {

// Two Box-Muller pairs per aligned load. The last pair can be padding.
struct Quad {
    uint4 rows[4][256];
};

__device__ inline std::uint64_t expand_byte(const Basis& basis, unsigned row, unsigned i) {
    std::uint64_t bits = row == 0 ? basis.shift : 0;
    #pragma unroll
    for (int b = 0; b < 8; ++b)
        if (i & (1u << b)) bits ^= basis.delta[8 * row + b];
    return bits;
}

static __global__ void expand(const Basis* basis, unsigned steps, Quad* table, float2* bridge) {
    // All paths use the same conditional weights. Compute them once with
    // the original device arithmetic, in the existing setup launch.
    const unsigned age = blockIdx.x * blockDim.x + threadIdx.x;
    if (blockIdx.y == 0 && age < steps) {
        if (age == 0) bridge[0] = {sqrtf(float(steps)), 0.f};
        else {
            const float inv = 1.f / float(steps - age + 1);
            bridge[age] = {inv, sqrtf(1.f - inv)};
        }
    }
    const unsigned pairs = (steps + 1) / 2;
    basis += std::size_t(blockIdx.y) * pairs;
    table += std::size_t(blockIdx.y) * ((pairs + 1) / 2);
    const unsigned row = blockIdx.x % 4;
    const unsigned q = blockIdx.x / 4;
    const unsigned i = threadIdx.x;
    const auto a = expand_byte(basis[2 * q], row, i);
    const auto b = 2 * q + 1 < pairs ? expand_byte(basis[2 * q + 1], row, i) : 0;
    table[q].rows[row][i] = make_uint4(unsigned(a), unsigned(a >> 32),
                                       unsigned(b), unsigned(b >> 32));
}

template<bool Wide>
__device__ inline uint4 words(const Quad& quad, unsigned id) {
    const auto& row = quad.rows;
    const uint4 a = row[0][id & 255], b = row[1][(id >> 8) & 255];
    const uint4 c = row[2][(id >> 16) & 255];
    uint4 d{};
    if constexpr (Wide) d = row[3][id >> 24];
    return {a.x ^ b.x ^ c.x ^ d.x, a.y ^ b.y ^ c.y ^ d.y,
            a.z ^ b.z ^ c.z ^ d.z, a.w ^ b.w ^ c.w ^ d.w};
}

// The centred grid bounds u in [2^-24, 1 - 2^-24]. Both log and
// reciprocal square root have normal inputs, so their subnormal paths
// can be omitted locally without relaxing the arithmetic in user code.
__device__ inline float normal_radius(float u) {
    // The hardware log has absolute error near one. Use the first two
    // terms of -2 log(1-d) there to avoid magnifying it in the square root.
    const float d = 1.0f - u;
    float lg;
    asm("lg2.approx.ftz.f32 %0, %1;" : "=f"(lg) : "f"(u));
    const float a = d < 0x1p-9f ? d * (2.0f + d) : -1.38629436111989f * lg;
    float y;
    asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(a));
    const float x = __fmul_rn(a, y);
    // Correct sqrt(a) using its fused residual, as in sqrtf's normal path.
    return __fmaf_rn(__fmaf_rn(-x, x, a), y * 0.5f, x);
}

__device__ inline float2 normal_pair(uint2 w) {
    // Centre the 23-bit cells and fold the phase into [-pi/2, pi/2].
    const float u = (w.x >> 9) * 0x1p-23f + 0x1p-24f;
    const int cells = static_cast<int>((w.y >> 8) & 0x007ffffe);
    const float theta = (0x003fffff - cells) * (6.2831853071795864f * 0x1p-24f);
    const float radius = normal_radius(u);
    float sine, cosine;
    __sincosf(theta, &sine, &cosine);
    const float r = __uint_as_float(__float_as_uint(radius) ^ (w.y & 0x80000000u));
    // Round before the model update, even when that update can fuse.
    return {__fmul_rn(r, sine), __fmul_rn(r, cosine)};
}

// Refill intervals are multiples of eight. Issue independent lookups
// together, but call the model in order and never step past a stop.
template<bool Wide, class Process, class State>
__device__ inline bool advance(const Quad* table, unsigned id, unsigned& age, unsigned end,
                               Process& process, State& state) {
    bool stopped = false;
    while (age + 8 <= end) {
        const uint4 a = words<Wide>(table[age / 4], id);
        const uint4 b = words<Wide>(table[age / 4 + 1], id);
        const float2 z[] = {normal_pair({a.x, a.y}), normal_pair({a.z, a.w}),
                            normal_pair({b.x, b.y}), normal_pair({b.z, b.w})};
        #pragma unroll
        for (int j = 0; j < 4; ++j) {
            stopped = process.step(state, age++, z[j].x);
            if (stopped) break;
            stopped = process.step(state, age++, z[j].y);
            if (stopped) break;
        }
        if (stopped) break;
    }
    while (!stopped && age < end) {
        const uint4 w = words<Wide>(table[age / 4], id);
        const float2 z = normal_pair(age & 2 ? uint2{w.z, w.w} : uint2{w.x, w.y});
        stopped = process.step(state, age++, z.x);
        if (!stopped && age < end) stopped = process.step(state, age++, z.y);
    }
    return stopped;
}

} // namespace cuda_mc::detail
