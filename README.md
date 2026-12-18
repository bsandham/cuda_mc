# cuda_mc

A CUDA Monte Carlo engine for stopped Gaussian paths. A scalar launch
estimates one payoff. A batch estimates several payoffs on the same paths.
Both accumulate FP64 statistics. An optional sequential Brownian bridge
can reduce the number of paths needed for a given error target.

See the [optimisation review](benchmarks/review.md) and [further tuning](benchmarks/tuning.md) for measurements,
accuracy checks and workload limitations.

## Build

Use CMake 3.25+, a C++23 compiler with `<experimental/simd>` and a CUDA
toolkit that supports C++17, CUB and Thrust. Tested with GCC 13 and 14, CUDA 12.8
and an RTX 4070 SUPER. CMake fetches and verifies the published
[simd_mc_sobol 0.3.0 headers](https://github.com/bsandham/sobol/releases/tag/v0.3.0).
Only the CPU translation unit uses them.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
./build/benchmark_sampling
./build/benchmark_sampling --validation
./build/benchmark_portfolio
./build/benchmark_sweep
./build/benchmark_replicates
cmake --install build --prefix "$PWD/build/prefix"
```

[CI](.github/workflows/ci.yml) targets SM 80, checks the Sobol tables against
the CPU library and builds and runs the installed package smoke test. The
engine test and benchmarks require a GPU. For a consumer, set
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

## Shared paths and Brownian bridges

Use a batch when every payoff uses the same path dynamics and stopping
rule. For example, several strikes can share a running sum and barrier.
Reserve up to 32 outputs with the fourth constructor argument. For
`N > 1`, return an indexable collection of N scalars from `finish` and
provide device storage for N consecutive `Moments`. Each output holds
its own marginal statistics. The estimates are correlated.

```cpp
#include <cuda/std/array>

struct TwoPayoffs : Walk {
    __device__ cuda::std::array<float, 2>
    finish(unsigned, float x, unsigned, bool stopped) const {
        return {x, stopped ? 1.f : 0.f};
    }
};

void simulate_both(cuda_mc::Moments* two_results) {
    cuda_mc::Engine engine(524288, 252, 42, 2);
    engine.launch_batch<2>({0, 524288}, TwoPayoffs{}, two_results, nullptr);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess)
        throw std::runtime_error("Simulation failed");
}
```

To try endpoint conditioning, replace `launch` with `launch_bridge` or
`launch_batch<N>` with `launch_bridge<N>`. This changes the Gaussian
sequence for a given ID, seed and horizon. It preserves split-range
reproducibility within the chosen mode. The first draw fixes the terminal
sum. Subsequent draws generate conditional increments in time order.
The model still sees one increment per step and the same stopping rules.
Measure error across independent seeds for your payoff before choosing it.

## Replicated runs

Use `Engine::replicated(capacity, steps, seeds, outputs)` to run the
same process on several scrambled nets. The fourth argument defaults
to one. For example, given the scalar `Walk` above and a device array
`out` containing at least three `Moments` objects, use

```cpp
void simulate_seeds(cuda_mc::Moments* out) {
    auto engine = cuda_mc::Engine::replicated(4096, 252, {11, 23, 47});
    engine.launch_bridge({0, 4096}, Walk{}, out, nullptr);
    if (cudaStreamSynchronize(nullptr) != cudaSuccess)
        throw std::runtime_error("Simulation failed");
}
```

Allocate **seeds.size() × N** device results for a launch with N
outputs. Result `r * N + k` corresponds to seed r and payoff k.
All grid rows have the same path IDs. Callbacks that write per-path
data must separate those writes by `blockIdx.y`, the zero-based seed
index. Keep the engine and results alive until the stream finishes.

Use independent scrambles to estimate uncertainty from the replicate
means. Repeated seeds repeat the same net. Each seed needs a separate
expanded table and partials. The grid supports 1–65,535 seeds subject
to available memory and signed 32-bit segment offsets.

## How it works

The CPU probes the zero and 32 single-bit indices of a linearly scrambled,
digitally shifted PathNet. The GPU expands this basis into four byte
lookups, each packing four dimensions. Every group of four steps uses
16 KiB of device storage. The maximum horizon is 1,000. Path IDs below
2²⁴ need only three lookups when the entire range fits. The kernel computes
four Box–Muller pairs together for each complete eight-step group.
Unused draws never reach the callbacks.

A scalar launch uses one path per lane up to 128 paths, or up to 32,768
paths for horizons longer than eight steps. Larger launches use warp
refill. Each refill warp owns up to 128 paths.
Every 64 steps a ballot identifies free lanes. When at least four are
free, they take new IDs. Survivors keep their state. After the last
admission lanes drain independently. Refill uses cached FP64 reciprocals
for bounded Welford updates. Batches always use one path per lane.
Fixed assignments merge within a block. A single block can write the
final result directly. Larger batches use a segmented reduction. Different reduction trees can change rounding.

## Benchmarks

[Sampling](benchmarks/sampling.cu) measures a stopped Gaussian walk over
524,288 paths and 252 steps. [Portfolio](benchmarks/portfolio.cu) compares
eight separate launches with a shared batch of down-and-out Asian calls.
Both run three warm-ups and 101 measured seeds. GPU time includes
simulation and reduction. Wall time starts before engine construction
and ends after copying the results to the host.

From a checkout containing the original revision, run
`benchmarks/compare.sh -G Ninja` for the full comparison. It creates a
separate ignored build directory and records the pilot and five runs.
See the [review](benchmarks/review.md) for the protocol.

Distributed under the [MIT licence](LICENSE).
