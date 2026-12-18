#pragma once

#include <cstdint>
#include <vector>

namespace cuda_mc::detail {

// Two adjacent PathNet dimensions, packed low then high.
struct Basis {
    std::uint64_t shift;
    std::uint64_t delta[32];
};

std::vector<Basis> prepare(int steps, std::uint64_t seed);

} // namespace cuda_mc::detail
