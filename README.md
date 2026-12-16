# cuda_mc

A header-only CUDA Monte Carlo engine for paths that may finish early.
It adapts the lane refill strategy from [simd_mc](https://github.com/bsandham/simd_mc)
to GPU warps. Neither the CPU project nor a separate Sobol installation is required.

## Build and test

Use CMake 3.25 or newer, a CUDA toolkit with C++17 support, and an NVIDIA GPU
with compute capability 8.0 or later. The tests and benchmarks run on the GPU.
This project has been tested with CUDA 12.8 on an RTX 4070 SUPER.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
./build/benchmark_scheduling
./build/benchmark_sampling
```

CMake targets the local GPU by default. For a build machine without a GPU,
pass the target architecture explicitly, for example `-DCMAKE_CUDA_ARCHITECTURES=89`.

## Execution

Each warp owns a contiguous range of path IDs. Each lane tracks its path's
state and age. When paths finish, the warp uses a ballot and population
counts to rank the vacancies. Each empty lane takes a fresh ID at its rank.
Survivors stay in their original threads. The scheduler needs no global work
queue, atomic reservations or state shuffles.

| Schedule | When to try it |
| --- | --- |
| `Fixed` | Uniform lifetimes or few early exits. Each thread handles one path. |
| `Refill<>` | Many early exits. A warp handles 512 paths, checking every eight steps for at least four vacancies. |
| `Refill<4, 8, 128>` | Smaller launches. Shorter tiles expose more parallelism. |
| `Refill<1, 1>` | Measure the cost of refilling every vacancy immediately. |

The template arguments are minimum vacancies, steps between refill checks
and paths per warp. Every transition still checks for termination. Once all
IDs in a tile have been assigned, the warp drains without further refill votes.

The caller supplies two device policies to [`launch`](include/cuda_mc/engine.cuh).

- `process.start(id)` returns fresh, default-constructible, assignable state.
- `process.step(state, age)` advances a single step and returns true to stop.
  The first age is zero. A stop on the final transition counts as a stop.
- `emit(id, state, steps, stopped)` runs once per path. Store results by ID
  because completion order depends on scheduling.

The policies run in divergent lanes. Avoid collectives that require every
thread in the warp or block to participate. The launch takes positive path
and step counts and returns a CUDA launch status. Keep device buffers alive
until the caller's stream completes and check for asynchronous errors.

For example, this kernel simulates a random walk and saves its final value
in a caller-provided device array.

```cpp
#include <cuda_mc/engine.cuh>
#include <cuda_mc/normal.cuh>

struct Walk {
    using Stream = cuda_mc::NormalStream<>;
    struct State { Stream rng; float x; };

    __device__ State start(unsigned id) const {
        return {Stream::start(42, id), 0.0f};
    }

    __device__ bool step(State& state, unsigned) const {
        state.x += state.rng.next();
        return state.x < -4.0f;
    }
};

struct Save {
    float* values;
    __device__ void operator()(unsigned id, const Walk::State& s, unsigned, bool) const {
        values[id] = s.x;
    }
};

cudaError_t simulate(float* values, int paths, cudaStream_t stream) {
    return cuda_mc::launch<cuda_mc::Refill<>>(paths, 252, Walk{}, Save{values}, stream);
}
```

## Sampling and statistics

`NormalStream<>` defaults to `Sobol<8>`. Logical groups of eight paths share a
digital shift for each pair of draws. Group width is independent of warp size.
`Sobol<N>` accepts powers of two from 1 through 32. This uses the first two
Sobol dimensions with a new shift for each pair. It does not construct a
single high-dimensional Sobol net for the entire path.

Include `<cuda_mc/philox.cuh>` and use `NormalStream<cuda_mc::Philox>` for
cuRAND Philox4x32-10. Both sources support `start(seed, id, first_pair)`.
Each stream keeps its spare Box–Muller draw in the path state. For a given
source, seed and path ID, the draw sequence is independent of refill order.
Path IDs restart at zero on each launch.

[`reduce_moments`](include/cuda_mc/moments.cuh) combines terminal samples
into a count, mean and centred sum of squares using FP64 Chan merges.
Query the scratch size with a null pointer, then reuse the allocation on
the same stream. Samples in a shifted group are dependent. Estimate uncertainty
from independently randomised runs.

## Benchmarks

- [Scheduling](benchmarks/scheduling.cu) checks every path's final bits and
  step count against a dedicated CUDA loop before timing. The optional
  `issued` buffer holds `warp_count<Schedule>(paths)` 64-bit counters.
  Utilisation measures live steps divided by issued lane-steps. The timed
  kernels omit diagnostics and reduction.
- [Sampling](benchmarks/sampling.cu) holds scheduling fixed and compares
  Sobol groups of 8 and 32 with Philox over 101 seeds. It reports time
  including reduction, across-seed standard deviation and RMSE. For a
  centred unit-variance random walk stopped at step T, the expected value
  of `(X_T² − T) / 252` is zero. This gives the experiment a known target.

## Install

```sh
cmake --install build --prefix "$PWD/build/install"
```

Point a CUDA-enabled CMake project at the install prefix with
`CMAKE_PREFIX_PATH`. Set its target GPU architecture to SM 80 or newer.

```cmake
find_package(cuda_mc CONFIG REQUIRED)
target_link_libraries(my_simulation PRIVATE cuda_mc::cuda_mc)
```

Distributed under the [MIT licence](LICENSE).
