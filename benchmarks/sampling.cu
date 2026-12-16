#include <cuda_mc/engine.cuh>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>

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

int main() {
    using cuda_mc::detail::check;
    using Clock = std::chrono::steady_clock;
    constexpr int paths = 1 << 19;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    cuda_mc::Moments* out;
    check(cudaMalloc(&out, sizeof(*out)));
    std::array<float, 101> setup{}, times{};
    for (float floor : {-0.5f, -4.f, -1000.f}) {
        double squares = 0;
        for (int i = -3; i < int(times.size()); ++i) {
            const auto begin = Clock::now();
            cuda_mc::Engine engine(paths, 252, 0x83d9e781ULL + i * 0x9e3779b97f4a7c15ULL);
            const auto elapsed = std::chrono::duration<float, std::milli>(Clock::now() - begin);
            check(cudaEventRecord(start));
            engine.launch({0, paths}, Walk{floor}, out, nullptr);
            check(cudaEventRecord(end));
            cuda_mc::Moments result;
            check(cudaMemcpy(&result, out, sizeof(result), cudaMemcpyDeviceToHost));
            if (result.count != paths || !std::isfinite(result.mean)) return 1;
            if (i < 0) continue;
            setup[i] = elapsed.count();
            check(cudaEventElapsedTime(&times[i], start, end));
            squares += result.mean * result.mean;
        }
        std::sort(setup.begin(), setup.end());
        std::sort(times.begin(), times.end());
        std::printf("floor %g  setup %.3f ms  GPU %.3f ms [%.3f, %.3f]  RMSE %.6g\n",
                    floor, setup[50], times[50], times.front(), times.back(),
                    std::sqrt(squares / times.size()));
    }
    check(cudaFree(out));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
