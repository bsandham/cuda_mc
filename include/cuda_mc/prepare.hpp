#pragma once

#include <sobol/path_basis.hpp>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace cuda_mc::detail {

using Basis = sobol::PathBasis;
std::vector<Basis> prepare(int steps, const std::uint64_t* seeds, std::size_t count,
                           unsigned last_id);

inline std::vector<Basis> prepare(int steps, std::uint64_t seed) {
    return prepare(steps, &seed, 1, ~0u);
}

} // namespace cuda_mc::detail
