# cuda_mc

A CUDA Monte Carlo engine with one execution path. Each step consumes one
standard normal draw. Each completed path contributes one scalar to FP64
statistics.

## Build

Use CMake 3.25+, a C++23 compiler with `<experimental/simd>` and a CUDA
toolkit that supports C++17 and CUB. Tested with GCC 13 and 14, CUDA 12.8
and an RTX 4070 SUPER. CMake fetches and verifies the published
[simd_mc_sobol 0.3.0 headers](https://github.com/bsandham/sobol/releases/tag/v0.3.0).
Only the CPU translation unit uses them.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
./build/benchmark_sampling
cmake --install build --prefix "$PWD/build/prefix"
```

[CI](.github/workflows/ci.yml) targets SM 80, checks the Sobol tables against
the CPU library and builds and runs the installed package smoke test. The
engine test and benchmark require a GPU. For a consumer, set
`CMAKE_PREFIX_PATH` to the install prefix, call `find_package(cuda_mc CONFIG REQUIRED)`
and link `cuda_mc::cuda_mc`. The installed static library includes the CPU
preparation code.

## Usage

```cpp
#include <cuda_mc/engine.cuh>

struct Walk {
    __device__ float start(unsigned id) const { return 0; }
    __device__ bool step(float& x, unsigned age, float z) const {
        x += z;
        return x < -4;
    }
    __device__ float finish(unsigned id, float x, unsigned steps, bool stopped) const {
        return x;
    }
};

void simulate(cuda_mc::Moments* device_result) {
    cuda_mc::Engine engine(524288, 252, 42);  // capacity, steps, seed
    engine.launch({0, 524288}, Walk{}, device_result, nullptr);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess)
        throw std::runtime_error("Simulation failed");
}
```

- `launch({first, count}, process, out, stream)` uses global 32-bit path IDs.
  The range must fit without wrapping and the count must fit the capacity.
  Split runs into disjoint ranges to preserve the same draws.
- `start` returns default-constructible, assignable state. Age starts at zero.
  A true return from `step` stops immediately, even on the last step.
  Callbacks can run in divergent lanes.
- The engine allocates once. Reuse it for serial launches on the same stream.
  Keep the engine and output alive until the stream finishes. Check stream
  errors. Invalid inputs throw `std::invalid_argument` and CUDA failures throw
  `std::runtime_error` when detected by the engine.
- The output holds `count`, `mean` and `m2` (sum of squared deviations).
  For uncertainty estimates, use independently seeded runs. Paths within
  one Sobol net are dependent.

## How it works

The CPU prepares a linearly scrambled and digitally shifted `PathNet`.
Probing zero and each single-bit index gives the shift and 32 contributions
needed to reconstruct any point. The CPU groups these into four byte lookups.
Each lookup packs two dimensions. The GPU combines the four entries with XOR
and uses Box–Muller to generate two adjacent steps. This uses 8 KiB per pair
of steps, up to 1,000 steps. An odd horizon discards the final spare draw.

Each warp owns 128 paths. Every eight steps it ranks vacancies with a ballot
and population counts. When at least four lanes are free, they take new IDs.
Survivors keep their state. After the last admission, lanes drain independently.
Sampling depends only on global ID, step and seed.

Each lane accumulates Welford statistics across refills. CUB merges one
summary per warp into the result. Splitting a run can change rounding in the
reduction.

## Benchmark

[The benchmark](benchmarks/sampling.cu) uses 524,288 paths, 252 steps and
101 seeds after three warm-ups. It measures construction including the
table upload separately from simulation and reduction. GPU timings exclude
the final result transfer. The error metric is the RMSE of the estimated
mean of `(X_T² − T) / 252` against zero for a stopped Gaussian walk.

Distributed under the [MIT licence](LICENSE).
