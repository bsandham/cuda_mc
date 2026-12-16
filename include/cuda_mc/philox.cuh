#pragma once

#include <curand_kernel.h>
#include <cstdint>

namespace cuda_mc {

// Assign one cuRAND Philox4x32-10 subsequence to each logical path. cuRAND
// offsets count 32-bit words, whereas the engine consumes pairs of words.
struct Philox {
    curandStatePhilox4_32_10_t state;

    __device__ static Philox start(std::uint64_t seed, unsigned id, unsigned first_pair = 0) {
        Philox source;
        curand_init(seed, id, 2ULL * first_pair, &source.state);
        return source;
    }

    __device__ uint2 next() { return {curand(&state), curand(&state)}; }
};

} // namespace cuda_mc
