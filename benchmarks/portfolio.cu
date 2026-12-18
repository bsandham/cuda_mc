#include <cuda_mc/engine.cuh>
#include <cuda/std/array>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>

using cuda_mc::detail::check;

constexpr int paths = 1 << 19;
constexpr int steps = 252;
constexpr int quotes = 8;
constexpr int runs = 101;

// One discretely monitored down-and-out arithmetic Asian call per strike.
// All strikes use the same initial level, barrier and GBM increments.
struct Asian {
    struct State { float log_spot, sum; };
    __device__ State start(unsigned) const { return {0, 0}; }
    __device__ bool step(State& s, unsigned, float z) const {
        s.log_spot += (0.05f - 0.02f) / steps + (0.2f / sqrtf(float(steps))) * z;
        const float spot = 100 * expf(s.log_spot);
        s.sum += spot;
        return spot < 80;
    }
    __device__ static float payoff(State s, bool stopped, int k) {
        const float strike = 80 + 5 * k;
        return stopped ? 0 : expf(-0.05f) * fmaxf(s.sum / steps - strike, 0.f);
    }
};

struct Single : Asian {
    int strike;
    __device__ float finish(unsigned, State s, unsigned, bool stopped) const {
        return payoff(s, stopped, strike);
    }
};

#ifndef SCALAR_ONLY
struct Portfolio : Asian {
    using Values = cuda::std::array<float, quotes>;
    __device__ Values finish(unsigned, State s, unsigned, bool stopped) const {
        Values values;
        #pragma unroll
        for (int k = 0; k < quotes; ++k) values[k] = payoff(s, stopped, k);
        return values;
    }
};
#endif

int main() {
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    cuda_mc::Moments* out;
    check(cudaMalloc(&out, quotes * sizeof(*out)));
    using Clock = std::chrono::steady_clock;
    std::array<float, runs> gpu[2]{}, wall[2]{};
    double max_mean = 0, max_m2 = 0, checksum = 0;
    for (int i = -3; i < runs; ++i) {
        const auto seed = 0x83d9e781ULL + i * 0x9e3779b97f4a7c15ULL;
        cuda_mc::Moments results[2][quotes];
        for (int pass = 0; pass < 2; ++pass) {
            const int mode = (pass + i + 4) % 2;
#ifdef SCALAR_ONLY
            if (mode) continue;
#endif
            const auto begin = Clock::now();
#ifdef SCALAR_ONLY
            cuda_mc::Engine engine(paths, steps, seed);
#else
            cuda_mc::Engine engine(paths, steps, seed, mode ? quotes : 1);
#endif
            check(cudaEventRecord(start));
            if (!mode) {
                for (int k = 0; k < quotes; ++k)
                    engine.launch({0, paths}, Single{{}, k}, out + k, nullptr);
            }
#ifndef SCALAR_ONLY
            else engine.launch_batch<quotes>({0, paths}, Portfolio{}, out, nullptr);
#endif
            check(cudaEventRecord(end));
            check(cudaMemcpy(results[mode], out, quotes * sizeof(*out), cudaMemcpyDeviceToHost));
            if (i >= 0) {
                wall[mode][i] = std::chrono::duration<float, std::milli>(Clock::now() - begin).count();
                check(cudaEventElapsedTime(&gpu[mode][i], start, end));
            }
        }
        for (int k = 0; k < quotes; ++k) {
            const auto a = results[0][k];
            if (a.count != paths || !std::isfinite(a.mean) || !std::isfinite(a.m2)) return 1;
            checksum += a.mean;
#ifndef SCALAR_ONLY
            const auto b = results[1][k];
            if (b.count != paths || !std::isfinite(b.mean) || !std::isfinite(b.m2)) return 1;
            max_mean = std::max(max_mean, std::abs(a.mean - b.mean));
            max_m2 = std::max(max_m2, std::abs(a.m2 - b.m2) / std::max(1., a.m2));
#endif
        }
    }
    auto report = [&](int mode) {
        auto& times = gpu[mode];
        std::sort(times.begin(), times.end());
        std::sort(wall[mode].begin(), wall[mode].end());
        std::printf("%s GPU %.4f ms [%.4f, %.4f] wall %.4f ms\n",
                    mode ? "batch" : "scalar", times[runs / 2], times.front(), times.back(),
                    wall[mode][runs / 2]);
    };
    std::printf("%d strikes, checksum %.12g\n", quotes, checksum);
    report(0);
#ifndef SCALAR_ONLY
    report(1);
    std::printf("GPU %.2fx, wall %.2fx, max mean delta %.3g, relative m2 delta %.3g\n",
                gpu[0][runs / 2] / gpu[1][runs / 2], wall[0][runs / 2] / wall[1][runs / 2],
                max_mean, max_m2);
#endif
    check(cudaFree(out));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
    return max_mean > 1.e-6 || max_m2 > 1.e-6;
}
