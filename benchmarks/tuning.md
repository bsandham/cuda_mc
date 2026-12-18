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
