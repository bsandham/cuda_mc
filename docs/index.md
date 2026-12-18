# cuda_mc

Simulate Gaussian paths on an NVIDIA GPU. A process describes how each
path starts, when it stops and what to measure at the end. The engine
handles Sobol sampling, scheduling and reduction.

**[Run a walk that stops at a barrier](tutorials/getting-started.md)** to see
a complete program, from allocation to checking the result.

| I want to… | Start here |
|---|---|
| Use the engine in another project | [Install the CMake package](how-to/install.md) |
| Compute several payoffs or measure uncertainty | [Choose a launch and size the output](how-to/launch.md) |
| Check a callback or a limit | [Contracts](reference/engine.md) and [generated C++ API](api/annotated.html) |
| Understand how path IDs map to draws | [Sampling and scheduling](explanation/design.md) |
| Evaluate performance | [Run the benchmarks](how-to/benchmark.md), [original review](explanation/review.md) and [further tuning](explanation/tuning.md) |
| Change the code or docs | [Contributor guide](how-to/contribute.md) |

The CPU prepares the tables using [simd_mc_sobol](https://bsandham.github.io/sobol/).
For the related CPU Monte Carlo library, see [simd_mc](https://bsandham.github.io/simd_mc/).
