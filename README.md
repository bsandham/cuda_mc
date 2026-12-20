# cuda_mc

[![CUDA build](https://github.com/bsandham/cuda_mc/actions/workflows/ci.yml/badge.svg)](https://github.com/bsandham/cuda_mc/actions/workflows/ci.yml)
[![Docs](https://github.com/bsandham/cuda_mc/actions/workflows/docs.yml/badge.svg)](https://bsandham.github.io/cuda_mc/)
[![MIT licence](https://img.shields.io/badge/licence-MIT-blue.svg)](LICENSE)

A CUDA Monte Carlo engine for Gaussian paths that can stop early. Supply a
state update, a stopping rule and a payoff. The engine generates scrambled
Sobol draws on the GPU and returns FP64 statistics for up to 32 payoffs
on the same paths.

[Run your first walk](https://bsandham.github.io/cuda_mc/tutorials/getting-started/) ·
[API](https://bsandham.github.io/cuda_mc/reference/engine/) ·
[Benchmarks](docs/explanation/review.md) ·
[Further tuning](docs/explanation/tuning.md) ·
[Contribute](CONTRIBUTING.md)

## Try it

From a checkout with CMake 3.25+, GCC 13 or 14, CUDA 12.8 and an NVIDIA GPU,
run the [stopped walk](examples/walk.cu). CMake fetches the checksum-verified
[Sobol v0.5.0 package](https://github.com/bsandham/sobol/releases/tag/v0.5.0).

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release && cmake --build build --target example_walk -j 3 && ./build/example_walk
```

The example prints the path count (524,288), mean final position and sum of
squared deviations. It stops a walk below −4 or after 252 steps.

Each step gets one normal increment. The horizon is 1–1,000 steps.
A batch shares one stopping rule. Use independent scrambles to estimate
uncertainty. The [launch guide](docs/how-to/launch.md) shows how.

**No GPU?** You can [check the CPU tables or edit the docs](CONTRIBUTING.md).
Hosted CI compiles the kernels and runs CPU checks. GPU execution is tested locally.

[Install with CMake](docs/how-to/install.md) ·
[Ask a question or report a bug](https://github.com/bsandham/cuda_mc/issues) ·
[MIT licence](LICENSE)
