#pragma once

#include <sobol/path_basis.hpp>
#include <cstdint>
#include <vector>

namespace cuda_mc::detail {

using Basis = sobol::PathBasis;
std::vector<Basis> prepare(int steps, std::uint64_t seed);

} // namespace cuda_mc::detail
