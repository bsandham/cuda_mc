# Sampling and scheduling

## Why a path keeps its draws

The engine uses [Sobol v0.5.0](https://github.com/bsandham/sobol/releases/tag/v0.5.0)
for direction numbers, linear matrix scrambling, digital shifts and Gray
coding. The CPU prepares ordered batches of packed coordinates, with up to
four OpenMP workers for large batches. A build without OpenMP executes
the same loop serially. Each pair holds a shift and 32 binary ID deltas.

The engine splits the four bytes of a path ID into two halves. Each half
uses 8 KiB of lookup storage per seed for every group of four steps. With
stream-ordered allocation support and capacity up to 65,536, construction
prepares only the low half. The engine retains the seeds for the first
range that reaches ID 65,536. That launch allocates and fills the upper
half on its stream. Ordinary launches reuse it thereafter. Larger engines
and devices without memory pool support prepare both halves at construction.

Box–Muller consumes two coordinates for each pair of Gaussian draws. For an
odd horizon the engine requests one extra Sobol dimension, since the final
increment still depends on both coordinates.

Each lookup returns four dimensions. The last global ID of a launch
selects two lookups below 2¹⁶, three below 2²⁴, or four otherwise.
For a complete
eight-step group the kernel computes four Box–Muller pairs together.
Unused draws never reach the callbacks.

The global ID selects the path even when it moves to a different launch.
This lets a caller split a range without saving per-thread generator state.
The seed, horizon and choice of direct or bridge sampling must stay fixed.

## Why the bridge can change accuracy

With T steps, the first normal z fixes the terminal sum at √T × z.
If m increments remain and must sum to R, the next increment has mean
R/m and variance (m−1)/m. The last increment is the residual. The model
still sees one increment per step in chronological order.

This puts the terminal value in the first Sobol dimension. It can help
when that value strongly influences the payoff. A stopping rule can depend
on much earlier values, so the [measured gains](review.md) depend on the
barrier. For a new process, [test both modes](../how-to/launch.md).

## When lanes get more work

A scalar launch uses one path per lane up to 128 paths, or up to 32,768
paths for horizons longer than eight steps. For 64–256 steps the cutoff
rises to 65,536 paths.

For at most 32 steps and at least 131,072 paths per seed, a scalar launch
divisible into full groups of 512 paths assigns one group per warp.
Each lane processes four groups of four paths, keeping the mean and
centred second moment in FP64. A balanced warp reduction combines the
16-path summaries. This changes the merge order and can change rounding.

Other scalar launches use warp refill. Each refill warp owns up to 128
paths. A ballot after 64 steps identifies free lanes. When at least four
are free, they take new IDs. Survivors keep their state. Polls continue
at 64-step intervals. With three lookup rows and at most 256 steps,
a poll with fewer than four vacancies switches that warp to finishing
each wave before admitting more paths. After the last admission the
lanes drain independently.

Multiple payoffs always use one path per lane. Fixed assignments merge
within a block. A single block can write final results directly. Larger
batches use a segmented reduction. Refill and the final within-block merge use cached FP64 reciprocals
for bounded Welford updates. These [scheduling and reduction choices](tuning.md)
can change rounding even when each path sees the same draws.
