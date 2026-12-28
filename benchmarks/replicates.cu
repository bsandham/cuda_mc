#include <cuda_mc/engine.cuh>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>

using cuda_mc::detail::check;

struct Walk {
    __device__ float start(unsigned) const { return 0; }
    __device__ bool step(float& x, unsigned, float z) const { return (x += z) < -4; }
    __device__ float finish(unsigned, float x, unsigned age, bool) const {
        return __fmaf_rn(x, x, -float(age)) / 252;
    }
};

int main() {
    constexpr int runs = 21, replicas = 32;
    using Clock = std::chrono::steady_clock;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    cuda_mc::Moments* out;
    check(cudaMalloc(&out, replicas * sizeof(*out)));
    std::vector<std::uint64_t> seeds(replicas);
    for (int paths : {4096, 32768, 131072}) {
        std::array<float, runs> gpu[3], wall[3];
        auto reused = cuda_mc::Engine::replicated(paths, 252, seeds);
        double max_mean = 0, max_m2 = 0;
        for (int i = -3; i < runs; ++i) {
            for (int r = 0; r < replicas; ++r)
                seeds[r] = 0x62dd5291ULL + (i * replicas + r) * 0x9e3779b97f4a7c15ULL;
            cuda_mc::Moments results[3][replicas];
            for (int pass = 0; pass < 3; ++pass) {
                const int mode = (pass + i + 3) % 3;
                const auto begin = Clock::now();
                std::vector<cuda_mc::Engine> engines;
                engines.reserve(replicas);
                if (mode == 2) reused.reseed(seeds, nullptr);
                else if (mode) engines.push_back(cuda_mc::Engine::replicated(paths, 252, seeds));
                else for (auto seed : seeds) engines.emplace_back(paths, 252, seed);

                check(cudaEventRecord(start));
                if (mode == 2) reused.launch_bridge({0, paths}, Walk{}, out, nullptr);
                for (std::size_t j = 0; j < engines.size(); ++j)
                    engines[j].launch_bridge({0, paths}, Walk{}, out + j, nullptr);
                check(cudaEventRecord(end));
                check(cudaMemcpy(results[mode], out, sizeof(results[mode]), cudaMemcpyDeviceToHost));
                if (i >= 0) {
                    wall[mode][i] = std::chrono::duration<float, std::milli>(Clock::now() - begin).count();
                    check(cudaEventElapsedTime(&gpu[mode][i], start, end));
                }
            }
            for (int mode : {1, 2}) for (int r = 0; r < replicas; ++r) {
                const auto a = results[0][r], b = results[mode][r];
                if (a.count != unsigned(paths) || a.count != b.count ||
                    !std::isfinite(a.mean - b.mean) || !std::isfinite(a.m2 - b.m2)) return 1;
                max_mean = std::max(max_mean, std::abs(a.mean - b.mean));
                max_m2 = std::max(max_m2, std::abs(a.m2 - b.m2) / std::max(1., a.m2));
            }
        }
        for (int mode : {0, 1, 2}) {
            std::sort(gpu[mode].begin(), gpu[mode].end());
            std::sort(wall[mode].begin(), wall[mode].end());
            std::printf("%d x %d %s GPU %.4f ms wall %.4f ms\n", replicas, paths,
                        mode == 2 ? "reseed" : mode ? "grouped" : "separate", gpu[mode][runs/2], wall[mode][runs/2]);
        }
        std::printf("max mean delta %.3g, relative M2 delta %.3g\n", max_mean, max_m2);
        if (max_mean > 1.e-10 || max_m2 > 1.e-10) return 1;
    }
    check(cudaFree(out));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
