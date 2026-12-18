#include <cuda_mc/engine.cuh>
#include <cuda_runtime.h>
#include <cstdio>
#include <memory>
#include <stdexcept>

struct Walk {
    __device__ float start(unsigned) const { return 0.f; }

    __device__ bool step(float& x, unsigned, float z) const {
        x += z;
        return x < -4.f;
    }

    __device__ float finish(unsigned, float x, unsigned, bool) const {
        return x;
    }
};

void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

int main() try {
    constexpr int paths = 524288;
    cuda_mc::Engine engine(paths, 252, 42);
    cuda_mc::Moments* out;
    check(cudaMallocManaged(&out, sizeof(*out)));
    std::unique_ptr<cuda_mc::Moments, decltype(&cudaFree)> result(out, cudaFree);

    engine.launch({0, paths}, Walk{}, result.get(), nullptr);
    check(cudaStreamSynchronize(nullptr));
    std::printf("paths=%u mean=%.6f m2=%.6f\n", result->count, result->mean, result->m2);
    return result->count == paths ? 0 : 1;
} catch (const std::exception& error) {
    std::fprintf(stderr, "%s\n", error.what());
    return 1;
}
