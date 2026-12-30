# Engine and callback contracts

Include `<cuda_mc/engine.cuh>` in a CUDA translation unit. All public
names are in `cuda_mc`. The [generated API](../api/annotated.html) lists
signatures from the header. Names in `cuda_mc::detail` are internal.

## Construction

| Argument | Contract |
|---|---|
| `capacity` | Positive `int`, maximum paths per seed per launch |
| `steps` | 1–1,000 equally spaced steps |
| `seed` | 64-bit unsigned scramble seed for `Engine(capacity, steps, seed, outputs)` |
| `seeds` | Vector of 1–65,535 seeds for `Engine::replicated(capacity, steps, seeds, outputs)` |
| `outputs` | 1–32 reserved payoffs per seed, default 1 |

Construction allocates device memory and synchronises the default stream.
The product of `ceil(capacity / 128)`, the number of seeds and the reserved
payoff count must fit a signed 32-bit segment offset. Available GPU memory
can impose a smaller limit.

Invalid capacity, steps, seed count or outputs, and an over-large segment
product, throw `std::invalid_argument` before any device allocation; CUDA
failures during construction throw `std::runtime_error`.

## Reusing the allocation

For repeated trials with new scrambles, call `engine.reseed(seeds, stream)`
with the original number of seeds (one for a scalar engine). Finish prior
work on this engine and retire any graphs using it first. Reseeding during
capture is unsupported. The call prepares a new host basis and queues the
table updates on the supplied stream. Launch on that stream or wait for
the updates before using another stream. The engine keeps the host upload
buffer alive. It retains any upper table already allocated.

```cpp
auto engine = cuda_mc::Engine::replicated(paths, steps, first_seeds);
engine.launch_bridge({0, paths}, walk, out, stream);
// Queue any result copy here, then check synchronisation before reuse.
if (cudaStreamSynchronize(stream) != cudaSuccess) throw std::runtime_error("trial failed");
engine.reseed(next_seeds, stream);
engine.launch_bridge({0, paths}, walk, out, stream);
```

## Launches

Each call takes `(PathRange range, Process process, Moments* out, cudaStream_t stream)`.
`PathRange{first, count}` selects `count` consecutive global IDs starting at
`first`. The count must be positive and within capacity. The last ID may
be 4,294,967,295. A range cannot wrap.

On devices with memory pool support, engines with capacity at most 65,536
defer half the lookup storage. The first range reaching ID 65,536 or higher
requests another `8192 × ceil(steps / 4) × seeds` bytes on the supplied
stream. Allow for this allocation even if construction succeeded. Larger
engines and devices without pool support allocate both halves up front.

Capturing that first high-ID launch adds allocation and free nodes to the
graph. The graph owns that storage during replay. It cannot be cloned,
nested as a child, or instantiated more than once concurrently. If you need
those operations, run a high-ID range outside capture first and synchronise
the stream. Keep the engine alive through every replay.

| Method | Output per seed | Increment order |
|---|---|---|
| `launch` | One scalar summary | Direct |
| `launch_batch<N>` | N summaries | Direct |
| `launch_bridge<N>` | N summaries, N defaults to 1 | Sequential Brownian bridge |

N must be in 1–32 and fit the reserved capacity. Pass a non-null device-accessible
buffer of at least **number of seeds × N** consecutive `Moments`. Each launch
overwrites it. Seed index r and payoff index k map to `out[r * N + k]`.

Launches enqueue work. Serialise calls sharing an engine, for example by
using the same stream. Keep the engine, result storage and any buffers used
by the callbacks alive through completion. Pass `nullptr` for the default stream.
Check the return from `cudaStreamSynchronize(stream)` before reading results on
the host. If a launch throws after enqueuing work, drain the stream before
destroying the engine or its buffers. Invalid arguments throw `std::invalid_argument`. The engine reports
detected CUDA errors as `std::runtime_error`.

## Device callbacks

The process is passed by value. Keep mutable path data in the state returned
by `start`. Callbacks can execute in divergent lanes.

| Callback | Contract |
|---|---|
| `start(unsigned id)` | Return default-constructible, assignable state for this global path ID. |
| `step(State& state, unsigned age, float z)` | Update the state with one standard normal increment. Age starts at zero. Return true to stop immediately, including on the last step. |
| `finish(unsigned id, State& state, unsigned steps, bool stopped)` | Return a scalar convertible to double for N = 1 or N indexable values for N > 1. The step count includes the stopping step. State may also be read by value. |

All seed rows see the same IDs. If callbacks write separate per-path data,
include `blockIdx.y` (the seed index) in the address calculation.

## Moments

`count` includes every path. `mean` is the arithmetic mean and `m2` is
the sum of squared deviations from that mean. Both accumulators are FP64.
Payoffs in a batch each have their own summary. The engine does not
return covariances. For error estimates, use
[independent scramble means](../how-to/launch.md#estimate-uncertainty).
