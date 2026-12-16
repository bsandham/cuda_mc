// Compile the device paths through the installed CMake target. These calls
// must reject invalid sizes before touching CUDA, even on a CPU-only runner.
#include <cuda_mc/fused.cuh>
#include <cuda_mc/normal.cuh>
#include <cuda_mc/philox.cuh>

struct Walk {
    struct State {
        cuda_mc::NormalStream<cuda_mc::Philox> rng;
        float x;
    };
    __device__ State start(unsigned id) const {
        return {cuda_mc::NormalStream<cuda_mc::Philox>::start(42, id), 0};
    }
    __device__ bool step(State& s, unsigned) const {
        s.x += s.rng.next();
        return s.x < -1;
    }
};

struct Value {
    __device__ float operator()(unsigned, const Walk::State& s, unsigned, bool) const {
        return s.x;
    }
};

int main() {
    using Schedule = cuda_mc::Refill<>;
    static_assert(cuda_mc::warp_count<Schedule>(513) == 2);
    static_assert(cuda_mc::PathRange{~0u, 1}.valid());
    static_assert(!cuda_mc::PathRange{~0u, 2}.valid());
    std::size_t bytes = 0;
    if (cuda_mc::launch<Schedule>(0, 10, Walk{}, Value{}) != cudaErrorInvalidValue)
        return 1;
    if (cuda_mc::launch_moments<Schedule>({0, 100}, 0, Walk{}, Value{}, nullptr,
                                          nullptr, bytes) != cudaErrorInvalidValue)
        return 2;
}
