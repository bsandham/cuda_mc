# Reproduce benchmarks

Use a Release build on an idle GPU. Record the commit, GPU, driver, target
architecture, compiler versions and any extra flags alongside the raw results.

```sh
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build -j 3
ctest --test-dir build --output-on-failure
./build/benchmark_sampling
./build/benchmark_sampling --validation
./build/benchmark_portfolio
./build/benchmark_sweep
./build/benchmark_replicates
```

| Driver | What to compare |
|---|---|
| [Sampling](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/sampling.cu) | Direct and bridge runs at several barriers. Use `--validation` for held-out seeds. |
| [Portfolio](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/portfolio.cu) | Eight separate Asian call payoffs against one shared batch. |
| [Sweep](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/sweep.cu) | Repeated launches on a prepared engine across path counts and horizons. |
| [Replicates](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/replicates.cu) | Separate engines against a grid of scrambles. Check mean and M2 deltas. |

For the original baseline, use a checkout containing commit `547b57e` and
run `benchmarks/compare.sh -G Ninja` with Ninja installed. The script builds
the baseline and current tree in a new ignored directory and records a pilot
and five alternating runs. The historical reports describe specific revisions.
Using today's tree changes the candidate in the comparison.

Read the [optimisation review](../explanation/review.md) for GPU and wall
timing boundaries and the [tuning report](../explanation/tuning.md) for the
individual changes. Check error across independent seeds before comparing
time to a fixed accuracy target.
