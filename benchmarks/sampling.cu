#include <cuda_mc/engine.cuh>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <cstring>

struct Walk {
    float floor;
    __device__ float start(unsigned) const { return 0; }
    __device__ bool step(float& x, unsigned, float z) const {
        x += z;
        return x < floor;
    }
    __device__ float finish(unsigned, float x, unsigned steps, bool) const {
        return __fmaf_rn(x, x, -float(steps)) / 252;
    }
};

int main(int argc, char** argv) {
    const bool validation = argc == 2 && std::strcmp(argv[1], "--validation") == 0;
    const bool pilot = argc == 2 && std::strcmp(argv[1], "--pilot") == 0;
    if (argc > 1 && !validation && !pilot) return 2;
    const int runs = pilot ? 32 : 101;
    const auto base = pilot ? 0xd2d9c05c69ULL : validation ? 0x74f012bc9ULL : 0x83d9e781ULL;
    using cuda_mc::detail::check;
    using Clock = std::chrono::steady_clock;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    cuda_mc::Moments* out;
    check(cudaMalloc(&out, sizeof(*out)));
    auto measure = [&](float floor, int paths, bool bridge) {
        std::array<float, 101> setup{}, times{}, wall{};
        double squares = 0;
        for (int i = -3; i < runs; ++i) {
            const auto begin = Clock::now();
            cuda_mc::Engine engine(paths, 252, base + i * 0x9e3779b97f4a7c15ULL);
            const auto elapsed = std::chrono::duration<float, std::milli>(Clock::now() - begin);
            check(cudaEventRecord(start));
#ifndef SCALAR_ONLY
            if (bridge) engine.launch_bridge({0, paths}, Walk{floor}, out, nullptr);
            else
#endif
                engine.launch({0, paths}, Walk{floor}, out, nullptr);
            check(cudaEventRecord(end));
            cuda_mc::Moments result;
            check(cudaMemcpy(&result, out, sizeof(result), cudaMemcpyDeviceToHost));
            if (result.count != unsigned(paths) || !std::isfinite(result.mean))
                throw std::runtime_error("Invalid result");
            if (i < 0) continue;
            wall[i] = std::chrono::duration<float, std::milli>(Clock::now() - begin).count();
            setup[i] = elapsed.count();
            check(cudaEventElapsedTime(&times[i], start, end));
            squares += result.mean * result.mean;
        }
        std::sort(setup.begin(), setup.begin() + runs);
        std::sort(times.begin(), times.begin() + runs);
        std::sort(wall.begin(), wall.begin() + runs);
        std::printf("floor %g  %s %d  setup %.4f ms  GPU %.4f ms [%.4f, %.4f]  "
                    "wall %.4f ms  RMSE %.7g\n",
                    floor, bridge ? "bridge" : "direct", paths, setup[runs / 2],
                    times[runs / 2], times.front(), times[runs - 1], wall[runs / 2],
                    std::sqrt(squares / runs));
    };

    for (float floor : {-0.5f, -4.f, -1000.f}) {
        // Freeze the first power of two reaching RMSE <= 0.001 in the pilot.
        if (pilot) {
            for (int p = 10; p <= 20; ++p) {
                measure(floor, 1 << p, false);
#ifndef SCALAR_ONLY
                measure(floor, 1 << p, true);
#endif
            }
        } else {
            measure(floor, 1 << 19, false);
#ifndef SCALAR_ONLY
            if (validation) measure(floor, floor == -1000.f ? 4096 : 131072, true);
#endif
        }
    }
    check(cudaFree(out));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
