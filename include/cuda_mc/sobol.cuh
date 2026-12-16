#pragma once

#include <cuda_runtime.h>
#include <cstdint>

namespace cuda_mc {

// The first two Sobol dimensions with a fresh digital shift per group and pair.
// Group by logical path, so a refill cannot change a survivor's future draws.
template<unsigned GroupSize = 8>
struct Sobol {
    static_assert(GroupSize > 0 && GroupSize <= 32 && (GroupSize & (GroupSize - 1)) == 0,
                  "Sobol group size must be a power of two from 1 to 32");
    unsigned radial, phase;
    std::uint64_t seed, base;
    unsigned pair;

    static constexpr std::uint64_t stride = 0x9e3779b97f4a7c15ULL;

    __device__ static Sobol start(std::uint64_t seed, unsigned id, unsigned first_pair = 0) {
        const unsigned i = id % GroupSize;
        const unsigned g = i ^ (i >> 1);
        // The first five direction words of dimension two, bit reversed.
        const unsigned y = (g & 1) ^ ((g & 2) ? 3 : 0) ^ ((g & 4) ? 5 : 0)
                         ^ ((g & 8) ? 15 : 0) ^ ((g & 16) ? 17 : 0);
        const auto group = static_cast<std::uint64_t>(id / GroupSize);
        return {__brev(g), __brev(y), seed, ((group << 32) + 1) * stride, first_pair};
    }

    __device__ uint2 words(unsigned index) const {
        auto x = (base + index * stride) ^ seed;
        x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
        x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
        x ^= x >> 31;
        return {radial ^ static_cast<unsigned>(x), phase ^ static_cast<unsigned>(x >> 32)};
    }

    __device__ uint2 next() { return words(pair++); }
};

} // namespace cuda_mc
