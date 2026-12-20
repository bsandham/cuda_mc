# Sampling and scheduling

## Why a path keeps its draws

The engine uses [Sobol v0.5.0](https://github.com/bsandham/sobol/releases/tag/v0.5.0)
for direction numbers, linear matrix scrambling, digital shifts and Gray
coding. The CPU prepares ordered batches of packed coordinates, with up to
four OpenMP workers for large batches. A build without OpenMP executes
the same loop serially. Each pair holds a shift and 32 binary ID deltas.

For capacities through 65,536, only the first 16 deltas are needed at
offset zero. The engine keeps the seeds and checks the last global ID
of every validated range. The first launch reaching ID 65,536 or higher
prepares all deltas and queues a replacement upload and expansion on that
launch's stream. The host buffer then lives with the engine. Subsequent
launches reuse the full table. Both cases give the same 32-bit draws.

Box–Muller consumes two coordinates for each pair of Gaussian draws. For an
odd horizon the engine requests one extra Sobol dimension, since the final
increment still depends on both coordinates.

The GPU expands the records into four byte lookups, each packing four
dimensions. Every group of four steps uses 16 KiB of table storage per seed.
When the whole range is below 2²⁴, three lookups suffice. For a complete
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
paths for horizons longer than eight steps. Larger scalar launches use
warp refill. Each refill warp owns up to 128 paths. Every 64 steps a
ballot identifies free lanes. When at least four are free, they take new
IDs. Survivors keep their state. After the last admission the lanes drain
independently.

Multiple payoffs always use one path per lane. Fixed assignments merge
within a block. A single block can write final results directly. Larger
batches use a segmented reduction. Refill uses cached FP64 reciprocals
for bounded Welford updates. These [scheduling and reduction choices](tuning.md)
can change rounding even when each path sees the same draws.
