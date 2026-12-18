// Reuse one engine to measure the device work in isolation from setup.
#include <cuda_mc/engine.cuh>
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>

using cuda_mc::detail::check;

struct StoppedSum {
    float floor;
    __device__ float start(unsigned) const { return 0; }
    __device__ bool step(float& x, unsigned, float z) const {
        x += z;
        return x < floor;
    }
    __device__ double finish(unsigned, float x, unsigned age, bool stopped) const {
        return double(x) + age + stopped;
    }
};

int main() {
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    cuda_mc::Moments* out;
    check(cudaMalloc(&out, sizeof(*out)));
    auto measure = [&](int paths, int steps, float floor, bool bridge, unsigned first = 0) {
        cuda_mc::Engine engine(paths, steps, 0x82cd97af298aULL);
        std::array<float, 21> times;
        const int repeats = paths < 65536 ? 64 : 8;
        for (int run = -3; run < int(times.size()); ++run) {
            check(cudaEventRecord(begin));
            for (int j = 0; j < repeats; ++j) {
                const cuda_mc::PathRange range{first, paths};
                if (bridge) engine.launch_bridge(range, StoppedSum{floor}, out, nullptr);
                else engine.launch(range, StoppedSum{floor}, out, nullptr);
            }
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            if (run >= 0) check(cudaEventElapsedTime(&times[run], begin, end));
        }
        cuda_mc::Moments result;
        check(cudaMemcpy(&result, out, sizeof(result), cudaMemcpyDeviceToHost));
        if (result.count != unsigned(paths) || !std::isfinite(result.mean) ||
            !std::isfinite(result.m2) || result.m2 < 0)
            throw std::runtime_error("Invalid simulation result");
        std::sort(times.begin(), times.end());
        std::printf("%s %u %d %d %g %.4f %.12g %.12g\n",
                    bridge ? "bridge" : "direct", first, paths, steps, floor,
                    times[times.size() / 2] * 1000 / repeats, result.mean, result.m2);
    };
    std::puts("method first paths steps floor median_us mean m2");
    for (int steps : {1, 4, 8, 32, 65, 252, 1000}) measure(524288, steps, -4, false);
    for (int n : {32, 128, 4096, 16384, 32768, 65536}) measure(n, 252, -4, false);
    for (float floor : {-0.5f, -1000.f}) measure(524288, 252, floor, false);
    measure(524288, 252, -4, false, ~0u - 524287);
    for (int n : {4096, 131072, 524288}) measure(n, 252, -4, true);
    measure(524288, 1000, -1000, true);
    check(cudaFree(out));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}
