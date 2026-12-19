#include <cuda_mc/prepare.hpp>
#include <sobol/path_net.hpp>
#include <stdexcept>

namespace cuda_mc::detail {

std::vector<Basis> prepare(int steps, std::uint64_t seed) {
    if (steps < 1 || steps > int(sobol::sobol_data::NUM_DIMS))
        throw std::invalid_argument("Sobol horizon must be in [1, 1000]");
    // Box–Muller needs both coordinates even for a single final increment.
    const unsigned dims = 2 * ((steps + 1) / 2);
    return sobol::PathNet(dims, seed, sobol::Scramble::LinearMatrixShift).packed_basis();
}

} // namespace cuda_mc::detail
