#pragma once

#include <cstdint>
#include <vector>

namespace cuda_mc::detail {

// Each entry packs two consecutive dimensions. Only byte zero carries the shift.
struct Pair {
    std::uint64_t words[4][256];
};

std::vector<Pair> prepare(int steps, std::uint64_t seed);

} // namespace cuda_mc::detail
