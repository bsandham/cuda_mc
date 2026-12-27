# CUDA engine optimisation review

18 December 2026 • RTX 4070 SUPER • baseline [547b57e](https://github.com/bsandham/cuda_mc/commit/547b57e6495fc3c42bb555cd55a773a9e32d8189)

**The original single-output benchmark improved by 1.45–2.29× on the
GPU.** The largest improvement at fixed path count came from computing
eight compatible payoffs together. This took 0.5372 ms on the GPU,
down from 5.1168 ms for eight calls to the original scalar API. A
separate, opt-in Brownian bridge reduced work at a fixed error target.

## Which change to use

| Workload | API | What changes |
|---|---|---|
| One payoff, existing stream | `launch` | Same indexed draws. FP64 reduction order can differ. |
| Shared dynamics and stopping rule | `launch_batch<N>` | Run the path once, return N values, reduce each separately. |
| Payoff driven by the terminal sum | `launch_bridge` or `launch_bridge<N>` | Change the ordering of Gaussian information. Validate RMSE for the actual payoff. |

## Measurements

The tables use the clean builds from [compare.sh](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/compare.sh). Each entry
is the median of five process medians. Each process warmed up three times
then measured 101 seeds. Brackets give the range of the five GPU medians
in milliseconds. We reversed the old/new order on alternate runs. The
portfolio driver also alternates scalar and batch order within a run.
Ratios divide the two medians. The five repetitions reuse the same seeds.

CUDA events surround simulation and all reductions. Wall time runs from
the start of construction through the synchronous result copy. It includes
CPU preparation, allocation, upload and table expansion. It excludes
context startup, output allocation and engine destruction. These are
warmed measurements on one WSL2 machine with an i5-14600KF, GCC 14.2,
NVCC 12.8.93, Release, SM 89 and default floating-point flags.

### Same paths, one scalar

[Sampling](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/sampling.cu) uses 524,288 paths, up to 252 steps and the
original seed schedule. A path stops at the first step below its floor.
The estimator is the mean of `(X_T² - T) / 252`, whose expectation is
zero by bounded optional stopping for an ideal standard Gaussian walk.

| Floor | Original GPU ms | New GPU ms | GPU gain | Wall ms, old → new | RMSE, both |
|---|---:|---:|---:|---:|---:|
| −0.5 | 0.2157 [0.2143, 0.2177] | 0.1485 [0.1483, 0.1485] | 1.45× | 0.4657 → 0.3059 | 0.000604431 |
| −4 | 0.4866 [0.4856, 0.4878] | 0.2128 [0.2120, 0.2130] | 2.29× | 0.7429 → 0.3605 | 0.000727539 |
| −1000 | 0.4969 [0.4922, 0.4980] | 0.2576 [0.2570, 0.2579] | 1.93× | 0.7582 → 0.4099 | 0.000882079 |

Setup medians fell from 0.200–0.206 ms to 0.099–0.107 ms. A caller
reusing an engine pays setup once. The 5× goal remains open for the
original fixed-path scalar workload.

### Same paths, eight payoffs

[Portfolio](https://github.com/bsandham/cuda_mc/blob/main/benchmarks/portfolio.cu) simulates 524,288 one-year GBM paths on 252
dates with initial spot 100, rate 5%, volatility 20% and no dividends.
It averages the post-step spots and knocks out below 80. The eight calls
have strikes 80 through 115 in steps of five. Each scalar comparator
reuses one engine per seed for all eight calls, with one final copy.
The batch evaluates all strikes in one finish callback.

| Implementation | GPU ms | Wall ms | GPU gain over original |
|---|---:|---:|---:|
| Original, eight launches | 5.1168 [5.1093, 5.7429] | 5.4356 | 1.00× |
| Optimised, eight launches | 3.1990 [3.1884, 3.2028] | 3.3712 | 1.60× |
| Optimised, one batch | 0.5372 [0.5353, 0.5405] | 0.7058 | **9.52×** |

The batch was **7.70× faster in wall time** than the original. Relative
to the improved scalar engine it was 5.95× faster on the GPU and 4.78×
faster in wall time. A separate five-run series gave 9.57× GPU and 7.65×
wall versus the original. The scalar checksum was 7238.06277217 in both
builds. Across strikes and seeds the largest batch versus new scalar mean
difference was 3.55e−15 and the largest relative M2 difference was
6.4e−16. This checks implementation agreement. Pricing-model accuracy requires a separate reference.

The speedup comes mostly from removing seven path traversals. It requires
one shared state and stop decision. Different strikes qualify in this
example. Different knock-out barriers would need a redesigned state.
A batch returns marginal moments and no cross-payoff covariances.

### Equal RMSE target, different paths

We fixed an absolute RMSE threshold of 0.001. The 32-seed pilot scanned
powers of two from 1,024 to 1,048,576 paths and selected the first passing
size per floor and method. Validation used 101 disjoint seeds and the
frozen sizes. All direct cases selected 524,288 paths. The original
and optimised direct versions agreed at the printed precision.

| Floor | Bridge paths | Direct / bridge RMSE | Original / bridge GPU ms | GPU gain | Original / bridge wall ms |
|---|---:|---:|---:|---:|---:|
| −0.5 | 131,072 | 0.000506 / 0.000701 | 0.2160 / 0.1022 | 2.11× | 0.4661 / 0.2569 |
| −4 | 131,072 | 0.000814 / 0.000825 | 0.4869 / 0.1362 | 3.57× | 0.7380 / 0.2877 |
| −1000 | 4,096 | 0.000833 / 0.000717 | 0.4944 / 0.0386 | 12.81× | 0.7552 / 0.1864 |

The last row is a favourable case. The walk effectively never stops,
so its terminal sum dominates. Setup and transfer limit the wall gain
to 4.05×. At −0.5 the direct estimate was more accurate than the bridge
estimate. Both passed the target. The grid is coarse, the pilot can
misrank borderline sizes and empirical RMSE has sampling uncertainty.
The bridge can cost more at a fixed path count.

## Research and implementation decisions

### Random access and the cost of preparing a seed

[NVIDIA's SobolQRNG sample](https://raw.githubusercontent.com/NVIDIA/cuda-samples/master/cpp/5_Domain_Specific/SobolQRNG/sobol_gpu.cu)
updates a coordinate across strided points using Gray-code XORs.
[cuRANDDx](https://docs.nvidia.com/cuda/curanddx/examples/sobol.html)
demonstrates scrambled 64-bit Sobol generation and comparison with
cuRAND. [OpenQMC](https://github.com/AcademySoftwareFoundation/openqmc)
illustrates precomputation and XOR scrambling in rendering. None of
these examples guarantees this project's indexed, linearly scrambled
[PathNet](https://github.com/bsandham/sobol/releases/tag/v0.3.0) stream.
A refilled lane can jump to a different ID and age. Keeping random access
also avoids storing a 504 MiB matrix of floats for the standard walk.

For each pair of dimensions the CPU still probes the shift and 32 bit
contributions. The GPU expands four 256-entry rows by XOR. This cuts
the 252-step upload from 1,032,192 to 33,264 bytes. The full lookup table
uses 1,032,192 bytes at this horizon. The [split layout](design.md#why-a-path-keeps-its-draws)
can start with 516,096 bytes. Construction borrows reduction
storage for the basis and synchronises before returning.

### Lookup, Gaussian transform and scheduling

Following [CUDA memory access guidance](https://docs.nvidia.com/cuda/cuda-c-best-practices-guide/),
two consecutive pairs occupy one aligned 128-bit entry. For ranges below
2²⁴ the fourth byte always contributes zero. For IDs below 2¹⁶ the third
byte also contributes zero. The original three-row kernel used six 128-bit
loads for eight full steps on SM 89. The original
issued four 64-bit loads per two steps. These are instruction counts.
Actual memory transactions depend on lane addresses and cache behaviour.

The engine keeps paired [Box–Muller generation](https://developer.nvidia.com/gpugems/gpugems3/part-vi-gpu-computing/chapter-37-efficient-random-number-generation-and-application).
The centred grid excludes zero and one. Only the bounded internal log
and reciprocal square root use [PTX approximate instructions](https://docs.nvidia.com/cuda/parallel-thread-execution/index.html)
with subnormal handling disabled. A fused residual corrects the square
root. The near-one polynomial and rounded output products remain.
No global fast-math flag changes user callbacks.

[Galgóczi's August 2026 preprint](https://arxiv.org/abs/2608.21396)
studies regrouping survivors in OptiX photon transport. That motivated
testing divergence separately from launch changes. Our CUDA prototypes
with a shared survivor queue and a separate global queue added work and
failed to improve all three regimes. Fixed assignment alone slowed
the early-stop case. We retained warp refill for large scalar workloads
and use a single path per lane up to 16,384 paths to expose parallelism.

A local sweep of refill intervals gave the following approximate medians
in ms. Each row used three runs of the direct benchmark.

| Steps between polls | −0.5 | −4 | −1000 |
|---|---:|---:|---:|
| 8 | 0.152 | 0.342 | 0.292 |
| 16 | 0.148 | 0.261 | 0.271 |
| 32 | 0.153 | 0.238 | 0.262 |
| 64 | 0.151 | 0.216 | 0.259 |
| 128 | 0.179 | 0.225 | 0.256 |

64 steps provided a good compromise. Stops still take effect immediately.
At the 16-step setting, forcing the fourth byte load raised the long-walk
time from 0.271 to 0.295 ms. Restoring the original log and square root
raised it to 0.312 ms. These effects interact and should not be multiplied.

### Shared work and statistics

Keeping eight separate Welford accumulators per lane took about 2.33 ms
in the first batch prototype. One path per lane lets full warps merge
equal-sized groups. Each merge uses weight ½ and adds
`group_size × (mean_b − mean_a)² / 2` to the combined M2. Partial warps
use count-aware CUB merges. Reducing four warp results within the block
cuts intermediate storage fourfold. One
[CUB segmented reduction](https://github.com/NVIDIA/cccl/blob/main/cub/cub/device/device_segmented_reduce.cuh)
then processes all outputs. This replaced eight device reductions and
lowered the batch time from about 0.64 to 0.54 ms. NVCC reported 44
registers for the narrow scalar walk, 54 with the bridge, and 60 for
the eight-strike batch, with no reported spills in those kernels.

### Effective dimension

[Ouyang, Guo and Wang, December 2026 preprint](https://arxiv.org/abs/2612.18492)
analyse Brownian bridge constructions for terminal SDE functionals on
refined grids. [Scoleri, Bianchetti and Kucherenko](https://arxiv.org/abs/2602.14354)
discuss payoff-dependent effects in finance. These results motivate
testing the construction. They do not establish an error rate for
this stopped walk.

[QuantLib](https://github.com/lballabio/QuantLib/blob/master/ql/methods/montecarlo/brownianbridge.hpp)
uses an endpoint and indexed intermediate levels. Here a sequential
construction needs one extra float of state. The first normal sets
`R = sqrt(T) × z₀`. For m remaining independent unit Gaussian increments
conditioned to sum to R, the next has mean R/m and variance (m−1)/m.
Subtract that increment from R and repeat. The last step consumes R.
This recovers the intended joint law for ideal independent normals,
up to the finite grid and arithmetic in the implementation. It changes
the QMC integrand. It does not add monitoring between steps.

## Verification and reproduction

Run from the repository root with the baseline commit available.

```sh
benchmarks/compare.sh -G Ninja -DCMAKE_CUDA_ARCHITECTURES=89
```

The script archives the baseline, builds the same drivers against both
versions, runs CTest and writes `pilot.txt` and `results.txt` in a fresh
ignored directory. The baseline uses only the scalar API. To reproduce
the local cached dependency setup, also supply
`-DFETCHCONTENT_SOURCE_DIR_SOBOL=/absolute/path/to/extracted/headers`.

- Both tests passed with SM 89 and SM 80 builds on the same Ada GPU.
  The installed-package consumer built and ran. SM 80 was a compilation
  target. All runs used the same physical GPU.
- The CPU test reconstructs 32-bit coordinates against PathNet. The GPU
  test checks expanded words, all 2²³ radius cells against the original
  CUDA expression, split ranges, odd horizons, stop flags, bridge prefixes,
  partial blocks and FP64 moments with large offsets.
- A temporary comparison hashed 14,155,776 path records per build across
  three floors, three ID ranges and 65, 252 and 1,000 steps. Ages, stop
  flags, sums and age-weighted sums produced the same SHA-256 digest.
- The driver denied Nsight Compute hardware counters. Nsight Systems
  captured CUDA API calls but no kernel timeline. Compute Sanitizer
  could not initialise the WDDM debugger interface. No occupancy,
  cache-hit, bandwidth or sanitizer result is inferred.
- The external projects above informed the design. Timings compare
  revisions of this engine only. Retune the polling interval and batch
  width for different GPUs, large states or expensive callbacks.
