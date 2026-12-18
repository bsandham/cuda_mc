# Further CUDA tuning

These measurements start from the previously optimised engine at
`326ec5b`. Each section compares one change with its immediate parent.
The hardware was an RTX 4070 SUPER under WSL2, with NVCC 12.8.93,
GCC 14.2, Release and SM 89. No global fast-math flags were used.

[The sweep](sweep.cu) holds the seed and engine fixed. Each timing uses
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
