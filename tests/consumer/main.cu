#include <cuda_mc/engine.cuh>

struct Walk {
    __device__ float start(unsigned) const { return 0; }
    __device__ bool step(float& x, unsigned, float z) const { return (x += z) < -4; }
    __device__ float finish(unsigned, float x, unsigned, bool) const { return x; }
};

// Instantiate the installed kernel and check validation on a CPU-only runner.
void run(cuda_mc::Engine& engine, cuda_mc::Moments* out) {
    engine.launch({0, 1024}, Walk{}, out, nullptr);
}

int main() {
    for (int steps : {0, -1, 1001}) {
        try {
            cuda_mc::Engine engine(1024, steps, 42);
            return 1;
        } catch (const std::invalid_argument&) {}
    }
}
