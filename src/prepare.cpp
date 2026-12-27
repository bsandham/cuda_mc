#include <cuda_mc/prepare.hpp>
#include <sobol/path_batch.hpp>
#include <stdexcept>

namespace cuda_mc::detail {

void validate_horizon(int steps) {
    if (steps < 1 || steps > int(sobol::sobol_data::NUM_DIMS))
        throw std::invalid_argument("Sobol horizon must be in [1, 1000]");
}

std::vector<Basis> prepare(int steps, const std::uint64_t* seeds, std::size_t count,
                           unsigned last_id) {
    validate_horizon(steps);
    // Box–Muller needs both coordinates even for a single final increment.
    const unsigned dims = 2 * ((steps + 1) / 2);
    return sobol::detail::packed_lms(dims, {seeds, count}, last_id);
}

} // namespace cuda_mc::detail
