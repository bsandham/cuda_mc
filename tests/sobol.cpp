#include <cuda_mc/prepare.hpp>
#include <sobol/path_net.hpp>
#include <bit>
#include <cstdio>
#include <random>
#include <stdexcept>

int main() {
    for (int steps : {0, -1, 1001}) {
        bool rejected = false;
        try {
            (void)cuda_mc::detail::prepare(steps, 42);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            std::fprintf(stderr, "prepare(%d) did not throw\n", steps);
            return 1;
        }
    }
    std::mt19937 random(42);
    for (auto seed : {0ULL, 0x917354b601234567ULL, ~0ULL}) {
        // Odd horizons 7/17/65 have pair counts 4/9/33, straddling the
        // four-steps-per-Quad grouping.
        for (int steps : {1, 2, 3, 7, 17, 65, 252, 999, 1000}) {
            const auto table = cuda_mc::detail::prepare(steps, seed);
            const unsigned dims = steps + (steps % 2);
            // The second coordinate of the last pair affects the Gaussian even
            // when the process never sees the second increment.
            const sobol::PathNet net(dims, seed, sobol::Scramble::LinearMatrixShift);
            sobol::PathNet::Cursor cpu(net);
            if (table.size() != dims / 2) return 1;
            for (unsigned i = 0; i < 1024; ++i) {
                const unsigned id = i < 256 ? i : i == 256 ? ~0u : random();
                cpu.seek_block(id / sobol::W * sobol::W);
                for (unsigned d = 0; d < dims; d += 2) {
                    const auto& basis = table[d / 2];
                    auto pair = basis.shift;
                    for (auto bits = id; bits; bits &= bits - 1)
                        pair ^= basis.delta[std::countr_zero(bits)];
                    if (unsigned(pair) != cpu.words(d)[id % sobol::W] ||
                        unsigned(pair >> 32) != cpu.words(d + 1)[id % sobol::W]) {
                        std::fprintf(stderr, "PathNet mismatch at steps=%d id=%u pair=%u\n",
                                     steps, id, d / 2);
                        return 1;
                    }
                }
            }
        }
    }
}
