#pragma once

#include <sobol/path_basis.hpp>
#include <cstdint>
#include <cstddef>
#include <vector>

namespace cuda_mc::detail {

// Basis packs two consecutive coordinates, the even dimension in the low
// 32 bits (see sobol's path_basis.hpp): shift is the packed coordinates
// at path zero, delta[b] the XOR delta for path-ID bit b.
using Basis = sobol::PathBasis;

void validate_horizon(int steps);

// Prepare the Sobol basis tables for `count` replicas.
//
// `steps` is the horizon in time steps and must lie in [1, 1000];
// anything else throws std::invalid_argument. The result holds
// count * ((steps + 1) / 2) bases, seed-major: replica r's table starts
// at offset r * ((steps + 1) / 2). Each basis covers a pair of
// coordinates, so an odd horizon's last basis carries one padding
// dimension alongside the final step.
//
// `last_id` is the largest path ID the table must serve. Below 65536
// only delta[0..15] are filled and delta[16..31] are zero, so the table
// is valid only for IDs under 65,536 (Engine re-expands it before any
// higher range); at or above 65536 all 32 deltas are filled.
std::vector<Basis> prepare(int steps, const std::uint64_t* seeds, std::size_t count,
                           unsigned last_id);

// Single-seed form: always prepares the full 32-delta table.
inline std::vector<Basis> prepare(int steps, std::uint64_t seed) {
    return prepare(steps, &seed, 1, ~0u);
}

} // namespace cuda_mc::detail
