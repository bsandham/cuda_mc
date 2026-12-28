# Further CUDA tuning

These measurements start from the previously optimised engine at
`326ec5b`. Each section compares one change with its immediate parent.
The hardware was an RTX 4070 SUPER under WSL2, with NVCC 12.8.93,
GCC 14.2, Release and SM 89. No global fast-math flags were used.

[The sweep](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/sweep.cu) holds the seed and engine fixed. Each timing uses
three warm-up groups and the median of 21 timed groups of 8 launches
(64 below 65,536 paths), including reduction. Numbers are microseconds
per launch. Brackets show the range of three process medians, alternating
the order of builds. Comparisons check counts, means and M2. This tests
throughput on one card. It cannot establish a worldwide ranking.

## 1. Bounded Welford weights

[TorchInductor's Welford optimisation](https://dev-discuss.pytorch.org/t/torchinductor-update-9-harden-vectorization-support-and-enhance-loop-optimizations-in-torchinductor-cpp-backend/2442)
caches reciprocals in its CPU backend. Here the warp owns at most 128
paths across all refills. A 129-entry FP64 table covers every nonempty
local update and scalar warp merge. Device-wide merges still divide.
Multiplying by a rounded reciprocal may change the last bits. The
large-offset moment tests passed.

| 524,288 paths, floor −4 | Before µs | After µs | Speedup |
|---|---:|---:|---:|
| 1 step | 92.53 [92.42, 103.17] | 55.78 [55.68, 55.79] | 1.66× |
| 32 steps | 97.00 [96.92, 108.11] | 61.40 [61.18, 61.57] | 1.58× |
| 252 steps | 217.22 [217.05, 232.96] | 198.40 [198.40, 199.17] | 1.09× |
| 1,000 steps | 588.29 [587.90, 588.93] | 584.41 [584.27, 588.93] | 1.01× |

For this first comparison compile the same sweep against the baseline
headers and library. Later commits include the CMake target.

## 2. Precompute sequential bridge weights

[QuantLib's bridge](https://github.com/lballabio/QuantLib/blob/master/ql/methods/montecarlo/brownianbridge.hpp)
stores conditional weights and standard deviations. Our sequential order
also has coefficients that depend only on age and horizon. The existing
table expansion kernel now computes the endpoint scale and each pair of
weights once per engine. This adds eight bytes per step, rounded to 256
bytes, for every engine. The tests check every weight at the maximum
horizon, including the final conditional innovation.

| Bridge paths, steps, floor | Before µs | After µs | Speedup |
|---|---:|---:|---:|
| 4,096, 252, −4 | 36.38 [36.16, 37.86] | 29.76 [29.63, 30.64] | 1.22× |
| 524,288, 252, −4 | 412.80 [407.00, 412.93] | 303.46 [301.70, 304.26] | 1.36× |
| 524,288, 1,000, −1000 | 2054.10 [2042.20, 2081.10] | 1382.02 [1376.64, 1387.26] | 1.49× |

The 101-seed validation retained the three bridge RMSEs reported in
[the original review](review.md). The direct 524,288-path, 252-step
case at −4 was flat at about 200 µs.

## 3. Finish single-block launches in place

[NVIDIA's 2026 kernel fusion article](https://developer.nvidia.com/blog/kernel-fusion-in-nvidia-cuda-optimizing-memory-traffic-and-launch-overhead/)
describes the cost of round-tripping intermediate data and launching
another kernel. At up to 128 paths the block already has all samples.
It can write the final moments to the caller for scalar, bridge and
portfolio launches. Specialising the block merge at compile time kept
its barrier out of larger scalar kernels. A runtime branch prototype
slowed the 524,288-path early-stop walk by about 3%.

| 252 steps, floor −4 | Before µs | After µs | Speedup |
|---|---:|---:|---:|
| 32 paths | 16.34 [15.41, 26.48] | 12.35 [12.31, 12.37] | 1.32× |
| 128 paths | 16.02 [16.00, 17.34] | 13.15 [12.99, 13.42] | 1.22× |
| 524,288 paths | 202.24 [198.53, 209.92] | 200.68 [199.30, 201.22] | 1.01× |

Timings at small grid sizes are sensitive to launch jitter. Tests cover
127, 128 and 129 paths, including partial and empty warps.

## 4. Match scalar scheduling to grid size

[NVIDIA's execution configuration guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
motivated a sweep of the trade-off between active warps and work per lane.
A 32,768-path run with refill exposes 256 warps. Assigning one path per
lane exposes 1,024. The latter now merges per block so both schedules
write one summary per 128 paths. This also removes the old jump in
workspace size at the schedule transition.

| 252 steps, floor −4 | Before µs | After µs | Speedup |
|---|---:|---:|---:|
| 4,096 paths | 19.48 [18.97, 26.09] | 17.10 [16.99, 17.11] | 1.14× |
| 16,384 paths | 29.02 [29.01, 29.11] | 22.02 [21.98, 22.06] | 1.32× |
| 32,768 paths | 45.17 [45.14, 45.22] | 29.01 [28.78, 29.52] | 1.56× |
| 65,536 paths | 48.79 [48.77, 48.90] | 48.86 [48.73, 48.90] | 1.00× |

Extending the policy to 65,536 paths hurt the 1,000-step walk at that
size. At 32,768 paths, eight-step walks also regressed. The final cutoff
is 32,768 paths for walks longer than eight steps. The single-block
case always uses fixed assignment. The unchanged 32-path case varied
from 12.50 to 14.27 µs in this comparison. Recheck these thresholds
on other GPUs and callbacks with larger state.

## 5. Group separately scrambled nets

[The SciPy QMC overview](https://docs.scipy.org/doc/scipy/reference/stats.qmc.html)
explains why independent randomisations are useful for estimating error.
[NVIDIA's transfer guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/)
suggests combining small uploads. `Engine::replicated` uploads the bases
together, maps seeds to grid rows, shares bridge weights and reduces
each seed and payoff in its own segment. There is no global reduction
across seeds. The caller chooses the seeds and the number of paths per
seed. Memory for the expanded tables scales linearly with seed count.

[The replication benchmark](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/replicates.cu) compares 32 separate engines
with one 32-seed engine on the 252-step bridge walk at floor −4.
The separate engines are all resident before GPU timing begins. Both
variants use one final host copy. Wall time includes construction through
the copy and excludes destruction. Each process measures 21 sets of 32
seeds after three warm-ups, alternating order. Numbers below compare
the separate driver built against parent `58b2827` with the grouped
implementation, using medians of three process medians.

| Paths per seed | Separate GPU ms | Grouped GPU ms | GPU gain | Wall ms, separate → grouped |
|---|---:|---:|---:|---:|
| 4,096 | 0.8970 [0.8970, 0.8980] | 0.1091 [0.1074, 0.1096] | 8.22× | 11.2434 → 3.7263 |
| 32,768 | 1.3444 [1.3435, 1.3445] | 0.6523 [0.6502, 0.6542] | 2.06× | 11.5335 → 4.2993 |
| 131,072 | 3.3782 [3.3778, 3.3783] | 1.9823 [1.9821, 1.9825] | 1.70× | 13.7595 → 5.5980 |

The same-build separate comparator measured 0.8980, 1.3445 and 3.3778
ms. Across the three sizes, the largest mean difference was 1.08e−18
and the largest relative M2 difference was 4.57e−16. The small-grid
advantage decreases as a single seed fills the GPU. With 32 seeds and
252 steps the full tables alone use 31.5 MiB. The
[split layout](design.md#why-a-path-keeps-its-draws) uses 15.75 MiB
until the upper half is needed on eligible engines.

## Combined results and external reference

The five changes target different cases. In three alternating process
runs of the existing 101-seed sampling benchmark, the direct 524,288-path
GPU medians changed as follows relative to `326ec5b`.

| Floor | Before ms | After ms | Gain | RMSE, both |
|---|---:|---:|---:|---:|
| −0.5 | 0.1487 | 0.1352 | 1.10× | 0.000604431 |
| −4 | 0.2130 | 0.2028 | 1.05× | 0.000727539 |
| −1000 | 0.2587 | 0.2540 | 1.02× | 0.000882079 |

The eight-strike batch was flat at 0.5387 versus 0.5396 ms. In the
fixed-seed sweep a 32,768-path walk at floor −4 improved from 48.45
to 29.00 µs. A 524,288-path bridge at the same floor improved from
425.86 to 305.15 µs. The 101-seed validation retained the three
bridge errors from the [previous review](review.md).

The optional [cuRAND reference](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/philox.cu) uses
[NVIDIA's vector Philox API](https://docs.nvidia.com/cuda/curand/device-api-overview.html),
one subsequence per path, in-kernel state initialisation, four normals
per draw and the same FP64 warp and device reduction primitives.
It runs the same stopped-walk estimator and 101-seed schedule as
[the project benchmark](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/sampling.cu). These are separate three-process
runs at equal path count. Wall time includes Sobol engine construction.
Philox reuses its output and reduction allocations across seeds.

| Floor | Philox / Sobol GPU ms | Philox / Sobol wall ms | Philox / Sobol RMSE |
|---|---:|---:|---:|
| −0.5 | 0.3883 / 0.1350 | 0.4373 / 0.2949 | 0.000821 / 0.000604 |
| −4 | 0.4126 / 0.2024 | 0.4649 / 0.3619 | 0.001182 / 0.000728 |
| −1000 | 0.4457 / 0.2540 | 0.5009 / 0.4013 | 0.001840 / 0.000882 |

This measures whole kernels with different sampling and scheduling.
The Philox version has no lane refill. The figures cannot isolate RNG
speed or rank this engine against other implementations worldwide.

Both SM 80 and SM 89 builds passed CTest on the same Ada card. The
installed consumer passed. A temporary comparison of 28,311,552
direct and bridge records per build produced identical hashes for
age, stop flag, sum and age-weighted sum across three floors, three ID
ranges and 65, 252 and 1,000 steps. Aggregate reductions may round
differently. Hardware counter and sanitizer limitations from the
[previous review](review.md) still apply.

### Reproduce

```sh
cmake -S . -B build-timing -G Ninja -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=89
cmake --build build-timing -j 3
ctest --test-dir build-timing --output-on-failure
build-timing/benchmark_sweep
build-timing/benchmark_replicates
build-timing/benchmark_sampling
build-timing/benchmark_sampling --validation
build-timing/benchmark_portfolio
# Optional, with cuRAND headers installed
/usr/local/cuda/bin/nvcc -O3 -std=c++17 -arch=sm_89 -Iinclude -Ibuild-timing/_deps/sobol-src/include benchmarks/philox.cu -o build-timing/philox
build-timing/philox
```

For a historical comparison, archive each revision into a separate
directory with `git archive` and build there. The original baseline
predates the sweep. Compile the current `benchmarks/sweep.cu` with
`nvcc -O3 -std=c++17 -arch=sm_89` against its include directory and
`libcuda_mc.a`. The replication driver already measures both strategies
in one build. For the parent build only the separate loop is applicable.

## Reusing tables across trials and scheduling medium grids

Compared with `cd2c0b5` on an RTX 4070 SUPER under WSL2, NVCC 12.8.93,
GCC 14.2, Release SM 89, 28 December 2026. Five process runs per build
alternated order. Entries are medians [min, max] of process medians.
GPU utilisation sampled before runs was 46–56%. The device was shared.

Nsight Systems traced the original replica benchmark. Allocation took 27%
of CUDA API time, stream synchronisation 20% and freeing 15%. Those are
API shares, not fractions of total runtime. The trace lacked kernel timings.
CUDA events in the benchmarks measure device work.

[Reseeding](../reference/engine.md#reusing-the-allocation) keeps the device
allocation and enqueues expansion before the walk on the same stream.
The following wall times include fresh scramble preparation through readback.
Each process measures 21 trials after three warm-ups. Reuse excludes one
initial construction. Fresh trials end before engine destruction.

| 32 seeds × paths, 252 steps | Fresh grouped ms | Reused ms | Speedup |
|---|---:|---:|---:|
| 4,096 | 1.126 [0.958, 1.214] | 0.398 [0.386, 0.406] | 2.83× |
| 32,768 | 1.711 [1.543, 1.727] | 0.978 [0.959, 1.060] | 1.75× |
| 131,072 | 4.212 [3.686, 4.603] | 3.350 [2.673, 3.522] | 1.26× |

Constructing 32 separate engines took 5.409 ms for 4,096 paths each.
The 13.58× difference includes the grouping feature already in the baseline.

For a mixed comparison, sum the six wall medians from
`benchmark_sampling --validation`, the batch wall median from
`benchmark_portfolio` and all three grouped wall medians from
`benchmark_replicates` per run. Switching those three to reseeding took
the sum from 9.299 [8.251, 9.739] to 6.956 [6.050, 7.114] ms (1.34×).
Fresh grouping on the new build gave 9.659 [8.333, 9.778] ms. This mix
weights each case once and excludes the one-time cost of reusable engines.

For 64–256 steps, fixed assignment now extends to 65,536 paths. Within
a block the final merge covers at most 128 paths and can use the same
reciprocal table as refill. The direct 65,536-path, 252-step walk at −4 in
`benchmark_sweep` fell from 47.232 [47.216, 47.360] to 39.424
[38.656, 39.808] µs. The equivalent 524,288-path walk was flat.
All 20 sweep cases matched printed means and M2 within 1e-10 scaled
tolerance. All six validation RMSEs and the portfolio checksum matched
at printed precision.

The 524,288-path bridge at 252 steps and −4 initially rose from 308 to
411 µs. Four further alternating runs per build gave 305.15–306.02 µs
before and 304.90–305.92 µs after. The simulation kernel's SASS matched
exactly. The initial slowdown did not reproduce.
