#include <cuda_mc/sobol.hpp>
#include <sobol/path_net.hpp>

namespace cuda_mc::detail {

std::vector<Pair> prepare(int steps, std::uint64_t seed) {
    if (steps < 1 || steps > int(sobol::sobol_data::NUM_DIMS))
        throw std::invalid_argument("Sobol horizon must be in [1, 1000]");
    const unsigned pairs = (steps + 1) / 2;
    const sobol::PathNet net(2 * pairs, seed, sobol::Scramble::LinearMatrixShift);
    sobol::PathNet::Cursor cursor(net);
    std::vector<Pair> table(pairs);
    auto read = [&](unsigned p, unsigned lane) {
        const std::uint64_t hi = cursor.words(2 * p + 1)[lane];
        return (hi << 32) | cursor.words(2 * p)[lane];
    };
    for (unsigned p = 0; p < pairs; ++p)
        table[p].words[0][0] = read(p, 0);

    // PathNet is affine over XOR. Probe each index bit through the public
    // cursor so the CPU library owns Gray coding, scrambling and directions.
    for (unsigned bit = 0; bit < 32; ++bit) {
        const unsigned id = 1u << bit;
        cursor.seek_block(id / sobol::W * sobol::W);
        const unsigned half = 1u << (bit % 8);
        for (unsigned p = 0; p < pairs; ++p) {
            const auto delta = read(p, id % sobol::W) ^ table[p].words[0][0];
            auto& row = table[p].words[bit / 8];
            for (unsigned i = 0; i < half; ++i) row[half + i] = row[i] ^ delta;
        }
    }
    return table;
}

} // namespace cuda_mc::detail
