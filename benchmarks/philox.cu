// Optional throughput reference for sampling.cu. Requires cuRAND headers.
// Independent Philox streams have different error characteristics from RQMC.
#include <cuda_mc/engine.cuh>
#include <curand_kernel.h>
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdio>

using cuda_mc::Moments;
using cuda_mc::detail::check;
constexpr int paths = 1 << 19;
constexpr int steps = 252;

__global__ void philox_walk(unsigned long long seed, float floor, Moments* partials) {
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    curandStatePhilox4_32_10_t rng;
    curand_init(seed, id, 0, &rng);
    float x = 0;
    int age = 0;
    static_assert(steps % 4 == 0);
    while (age < steps) {
        const float4 z = curand_normal4(&rng);
        ++age;
        if ((x += z.x) < floor) break;
        ++age;
        if ((x += z.y) < floor) break;
        ++age;
        if ((x += z.z) < floor) break;
        ++age;
        if ((x += z.w) < floor) break;
    }
    const auto m = cuda_mc::detail::balanced(__fmaf_rn(x, x, -float(age)) / steps);
    if (id % 32 == 0) partials[id / 32] = m;
}

int main() {
    using Clock = std::chrono::steady_clock;
    using cuda_mc::detail::Merge;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    Moments *out, *partials;
    check(cudaMalloc(&out, sizeof(*out)));
    check(cudaMalloc(&partials, paths / 32 * sizeof(*out)));
    void* temp = nullptr;
    std::size_t bytes = 0;
    check(cub::DeviceReduce::Reduce(temp, bytes, partials, out, paths / 32, Merge<>{}, Moments{}));
    check(cudaMalloc(&temp, bytes));
    for (float floor : {-0.5f, -4.f, -1000.f}) {
        std::array<float, 101> times{}, wall{};
        double squares = 0;
        for (int i = -3; i < int(times.size()); ++i) {
            const auto seed = 0x83d9e781ULL + i * 0x9e3779b97f4a7c15ULL;
            const auto begin = Clock::now();
            check(cudaEventRecord(start));
            philox_walk<<<paths / 128, 128>>>(seed, floor, partials);
            check(cudaGetLastError());
            auto size = bytes;
            check(cub::DeviceReduce::Reduce(temp, size, partials, out, paths / 32, Merge<>{}, Moments{}));
            check(cudaEventRecord(end));
            Moments result;
            check(cudaMemcpy(&result, out, sizeof(result), cudaMemcpyDeviceToHost));
            if (result.count != paths || !std::isfinite(result.mean) || !std::isfinite(result.m2))
                return 1;
            if (i < 0) continue;
            wall[i] = std::chrono::duration<float, std::milli>(Clock::now() - begin).count();
            check(cudaEventElapsedTime(&times[i], start, end));
            squares += result.mean * result.mean;
        }
        std::sort(times.begin(), times.end());
        std::sort(wall.begin(), wall.end());
        std::printf("floor %g Philox GPU %.4f ms wall %.4f ms RMSE %.7g\n",
                    floor, times[50], wall[50], std::sqrt(squares / times.size()));
    }
    check(cudaFree(temp));
    check(cudaFree(partials));
    check(cudaFree(out));
    check(cudaEventDestroy(start));
    check(cudaEventDestroy(end));
}
