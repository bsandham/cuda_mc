# Share paths and estimate error

Start with the original [walk example](../tutorials/getting-started.md).
The following changes let you measure final position and barrier hits
together, then repeat the experiment across three independent scrambles.

## Collect two payoffs

Add this definition after `Walk`. Both quantities depend on the same dynamics
and stopping rule, so they can share the path.

```cpp
#include <cuda/std/array>

struct TwoPayoffs : Walk {
    __device__ cuda::std::array<float, 2>
    finish(unsigned, float x, unsigned, bool stopped) const {
        return {x, stopped ? 1.f : 0.f};
    }
};
```

Replace the body of the example's `main` up to the `catch` block. Reserve
two outputs at construction and allocate two results on the device.

```cpp
constexpr int paths = 524288;
cuda_mc::Engine engine(paths, 252, 42, 2);
cuda_mc::Moments* out;
check(cudaMallocManaged(&out, 2 * sizeof(*out)));
std::unique_ptr<cuda_mc::Moments, decltype(&cudaFree)> result(out, cudaFree);
engine.launch_batch<2>({0, paths}, TwoPayoffs{}, out, nullptr);
check(cudaStreamSynchronize(nullptr));
std::printf("position=%.6f stopped=%.6f\n", out[0].mean, out[1].mean);
return 0;
```

Rebuild the example. The first mean should agree with the original walk
within floating-point rounding. On the tutorial machine the example printed
`position=0.000469 stopped=0.773012`. The second mean is the proportion of
paths that hit the barrier. These two estimates are correlated.

## Estimate uncertainty

Keep `TwoPayoffs`. Replace the body again to use three seeds and six results.

```cpp
constexpr int paths = 524288;
auto engine = cuda_mc::Engine::replicated(paths, 252, {11, 23, 47}, 2);
cuda_mc::Moments* out;
check(cudaMallocManaged(&out, 6 * sizeof(*out)));
std::unique_ptr<cuda_mc::Moments, decltype(&cudaFree)> result(out, cudaFree);
engine.launch_batch<2>({0, paths}, TwoPayoffs{}, out, nullptr);
check(cudaStreamSynchronize(nullptr));
for (int r = 0; r < 3; ++r)
    std::printf("position=%.6f stopped=%.6f\n", out[2*r].mean, out[2*r+1].mean);
return 0;
```

For each payoff, average the replicate means. Estimate the standard error
of that average by dividing their sample standard deviation by the square
root of the number of independent scrambles. Three seeds demonstrate the
layout. Use more for a stable estimate. Paths within a single Sobol net are
dependent, and repeated seeds repeat the same net.

## Try a Brownian bridge

Change `launch_batch<2>` to `launch_bridge<2>` in either version. For one
scalar result, change `launch` to `launch_bridge`. The callback still sees
chronological increments, but the first normal now fixes the terminal sum.
Compare [error across seeds](benchmark.md) for your payoff before choosing
a mode.

## Split a large run

For 524,288 paths, launch `{0, 262144}` then `{262144, 262144}` on the
same stream with separate output buffers. Keep the seed, horizon and mode
fixed to preserve the draws for each ID. Combine the means by weighting
each by its path count. The [reduction order](../explanation/design.md)
can change the last bits.
