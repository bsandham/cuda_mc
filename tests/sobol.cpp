#include <cuda_mc/prepare.hpp>
#include <sobol/path_net.hpp>
#include <bit>
#include <cstdio>
#include <cstring>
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
    // An odd horizon prepares the same table as the next even horizon:
    // Box-Muller consumes both coordinates of the final pair even when
    // the process never sees the second increment, so prepare() rounds
    // the dimension count up (dims = 2 * ((steps + 1) / 2)). Pin that
    // the rounding is exact, not an extra zeroed or shifted pair.
    for (auto seed : {42ULL, ~0ULL}) {
        for (int odd : {1, 65, 251, 999}) {
            const auto odd_table = cuda_mc::detail::prepare(odd, seed);
            const auto even_table = cuda_mc::detail::prepare(odd + 1, seed);
            if (odd_table.size() != even_table.size() ||
                std::memcmp(odd_table.data(), even_table.data(),
                            odd_table.size() * sizeof(odd_table[0])) != 0) {
                std::fprintf(stderr,
                             "prepare(%d) table differs from prepare(%d)\n",
                             odd, odd + 1);
                return 1;
            }
        }
    }
    const std::vector<std::uint64_t> seeds{42, 0, 17, ~0ULL, 42};
    for (unsigned last : {65535u, 65536u, ~0u}) {
        const auto batch = cuda_mc::detail::prepare(251, seeds.data(), seeds.size(), last);
        if (batch.size() != 126 * seeds.size()) return 1;
        for (unsigned r = 0; r < seeds.size(); ++r) {
            const auto full = cuda_mc::detail::prepare(251, seeds[r]);
            for (unsigned p = 0; p < full.size(); ++p) {
                const auto& pair = batch[126 * r + p];
                if (pair.shift != full[p].shift) return 1;
                for (unsigned bit = 0; bit < 32; ++bit)
                    if (pair.delta[bit] != (bit < 16 || last >= 65536 ? full[p].delta[bit] : 0))
                        return 1;
            }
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
