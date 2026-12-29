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
    // prepare() is a pure function of (steps, seed): the same seed twice
    // gives a byte-identical table (replicated-seed reproducibility relies
    // on it), and different seeds move at least one shift, so replicas are
    // genuinely different scrambles rather than copies.
    for (int steps : {1, 65, 252}) {
        const auto first = cuda_mc::detail::prepare(steps, 42);
        const auto again = cuda_mc::detail::prepare(steps, 42);
        if (first.size() != again.size() ||
            std::memcmp(first.data(), again.data(),
                        first.size() * sizeof(first[0])) != 0) {
            std::fprintf(stderr, "prepare(%d, 42) is not deterministic\n", steps);
            return 1;
        }
        for (auto seed : {0ULL, 1ULL, ~0ULL}) {
            const auto other = cuda_mc::detail::prepare(steps, seed);
            bool shift_differs = false;
            for (unsigned p = 0; p < first.size(); ++p)
                shift_differs = shift_differs || other[p].shift != first[p].shift;
            if (!shift_differs) {
                std::fprintf(stderr,
                             "prepare(%d) seed %llu shifts match seed 42\n",
                             steps, (unsigned long long)seed);
                return 1;
            }
        }
    }
    // Affine-basis identities at the extreme ids: reconstruction
    // (shift XOR delta[b] for each set bit b of the id) must match the
    // PathNet cursor at id 0, at every single-bit id 1u<<b -- the high
    // bits b >= 8 are the ones a short table or a truncated delta array
    // would get wrong -- and at ~0u, where all 32 deltas combine.
    {
        const auto table = cuda_mc::detail::prepare(65, 42);
        const sobol::PathNet net(66, 42, sobol::Scramble::LinearMatrixShift);
        sobol::PathNet::Cursor cpu(net);
        std::vector<unsigned> ids{0u, ~0u};
        for (unsigned b = 0; b < 32; ++b) ids.push_back(1u << b);
        for (unsigned id : ids) {
            cpu.seek_block(id / sobol::W * sobol::W);
            for (unsigned d = 0; d < 66; d += 2) {
                const auto& basis = table[d / 2];
                auto pair = basis.shift;
                for (auto bits = id; bits; bits &= bits - 1)
                    pair ^= basis.delta[std::countr_zero(bits)];
                if (unsigned(pair) != cpu.words(d)[id % sobol::W] ||
                    unsigned(pair >> 32) != cpu.words(d + 1)[id % sobol::W]) {
                    std::fprintf(stderr,
                                 "basis identity mismatch at id=%u pair=%u\n",
                                 id, d / 2);
                    return 1;
                }
            }
        }
    }
    const std::vector<std::uint64_t> seeds{42, 0, 17, ~0ULL, 42};
    for (unsigned last : {65535u, 65536u, ~0u}) {
        const auto batch = cuda_mc::detail::prepare(251, seeds.data(), seeds.size(), last);
        if (batch.size() != 126 * seeds.size()) {
            std::fprintf(stderr,
                         "batch prepare last=%u size %zu, expected %zu\n",
                         last, batch.size(), 126 * seeds.size());
            return 1;
        }
        for (unsigned r = 0; r < seeds.size(); ++r) {
            const auto full = cuda_mc::detail::prepare(251, seeds[r]);
            for (unsigned p = 0; p < full.size(); ++p) {
                const auto& pair = batch[126 * r + p];
                if (pair.shift != full[p].shift) {
                    std::fprintf(stderr,
                                 "batch prepare last=%u replica=%u pair=%u "
                                 "shift %llu, expected %llu\n",
                                 last, r, p,
                                 (unsigned long long)pair.shift,
                                 (unsigned long long)full[p].shift);
                    return 1;
                }
                for (unsigned bit = 0; bit < 32; ++bit) {
                    const auto expected =
                        bit < 16 || last >= 65536 ? full[p].delta[bit] : 0;
                    if (pair.delta[bit] != expected) {
                        std::fprintf(stderr,
                                     "batch prepare last=%u replica=%u "
                                     "pair=%u bit=%u delta %llu, expected %llu\n",
                                     last, r, p, bit,
                                     (unsigned long long)pair.delta[bit],
                                     (unsigned long long)expected);
                        return 1;
                    }
                }
            }
        }
    }
    // Batch prepare edges: an empty batch is empty (and never dereferences
    // the null seed pointer), a one-seed batch is byte-identical to the
    // single-seed overload, and horizon validation runs before any seed
    // is touched, so invalid steps throw even with count 0 / null seeds.
    if (!cuda_mc::detail::prepare(65, nullptr, 0, 0).empty()) {
        std::fprintf(stderr, "prepare(65, nullptr, 0, 0) is not empty\n");
        return 1;
    }
    {
        const std::uint64_t seed = ~0ULL;
        const auto batch = cuda_mc::detail::prepare(65, &seed, 1, ~0u);
        const auto single = cuda_mc::detail::prepare(65, seed);
        if (batch.size() != single.size() ||
            std::memcmp(batch.data(), single.data(),
                        batch.size() * sizeof(batch[0])) != 0) {
            std::fprintf(stderr,
                         "one-seed batch prepare differs from single-seed\n");
            return 1;
        }
    }
    for (int steps : {0, -1, 1001}) {
        bool rejected = false;
        try {
            (void)cuda_mc::detail::prepare(steps, nullptr, 0, 0);
        } catch (const std::invalid_argument&) {
            rejected = true;
        }
        if (!rejected) {
            std::fprintf(stderr,
                         "batch prepare(%d, nullptr, 0, 0) did not throw\n",
                         steps);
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
