#include <cuda_mc/sobol.hpp>
#include <sobol/path_net.hpp>
#include <bit>
#include <cstdio>
#include <random>

int main() {
    std::mt19937 random(42);
    for (auto seed : {0ULL, 0x917354b601234567ULL, ~0ULL}) {
        const auto table = cuda_mc::detail::prepare(999, seed);
        const sobol::PathNet net(1000, seed, sobol::Scramble::LinearMatrixShift);
        sobol::PathNet::Cursor cpu(net);
        if (table.size() != 500) return 1;
        for (unsigned i = 0; i < 1024; ++i) {
            const unsigned id = i < 256 ? i : i == 256 ? ~0u : random();
            cpu.seek_block(id / sobol::W * sobol::W);
            for (unsigned d = 0; d < 1000; ++d) {
                const auto& basis = table[d / 2];
                auto pair = basis.shift;
                for (auto bits = id; bits; bits &= bits - 1)
                    pair ^= basis.delta[std::countr_zero(bits)];
                if (unsigned(pair >> (32 * (d % 2))) != cpu.words(d)[id % sobol::W]) {
                    std::fprintf(stderr, "PathNet mismatch at path %u, dimension %u\n", id, d);
                    return 1;
                }
            }
        }
    }
}
