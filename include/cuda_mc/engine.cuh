#pragma once

#include "sampling.cuh"
#include "bridge.cuh"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cub/warp/warp_reduce.cuh>
#include <algorithm>
#include <limits>
#include <memory>
#include <stdexcept>
#include <vector>

/// CUDA simulation of stopped Gaussian paths.
namespace cuda_mc {

/// Contiguous global path IDs for one launch. The last ID must fit in 32 bits.
struct PathRange {
    unsigned first; ///< First ID, inclusive.
    int count;      ///< Number of paths per seed, from one to the engine capacity.
};

/// Summary for one payoff under one scramble, including paths that stopped early.
struct Moments {
    double mean;    ///< Arithmetic mean of the values returned by finish.
    double m2;      ///< Sum of squared deviations from the mean.
    unsigned count; ///< Number of completed paths.
};

namespace detail {

// A refill warp owns at most this many paths, including refills.
constexpr unsigned max_tile = 128;
struct Reciprocals {
    double value[max_tile + 1];
    constexpr Reciprocals() : value{} {
        for (unsigned i = 1; i <= max_tile; ++i) value[i] = 1.0 / i;
    }
};
static __device__ const Reciprocals reciprocals{};

template<bool WithinTile = false>
struct Merge {
    __host__ __device__ Moments operator()(Moments a, Moments b) const {
        if (a.count == 0) return b;
        if (b.count == 0) return a;
        const unsigned count = a.count + b.count;
        const double delta = b.mean - a.mean;
        double weight;
#ifdef __CUDA_ARCH__
        if constexpr (WithinTile) weight = b.count * reciprocals.value[count];
        else
#endif
            weight = a.count == b.count ? 0.5 : double(b.count) / count;
        return {a.mean + delta * weight,
                a.m2 + b.m2 + delta * delta * a.count * weight, count};
    }
};

struct Segment {
    int stride;
    __host__ __device__ int operator()(int i) const { return i * stride; }
};

inline cudaError_t reduce_batch(void* temp, std::size_t& bytes, Moments* in, Moments* out,
                                int n, int outputs, cudaStream_t stream) {
    // One contiguous segment per output. Generate offsets without an
    // allocation or a device copy, even for a short final launch.
    auto starts = thrust::make_transform_iterator(thrust::make_counting_iterator(0), Segment{n});
    return cub::DeviceSegmentedReduce::Reduce(temp, bytes, in, out, outputs, starts, starts + 1,
                                               Merge<>{}, Moments{}, stream);
}

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

// Short launches need enough warps to cover the device.
// At longer horizons, refill pays off earlier as path lengths diverge.
constexpr int small_range(unsigned steps) {
    return steps >= 64 && steps <= 256 ? 65536 : 32768;
}

constexpr unsigned poll = 64;

__device__ inline Moments balanced(double value, double m2 = 0, unsigned per_lane = 1) {
    // Each stage combines two groups of the same size. The mean weight
    // is exactly 1/2, and the cross term in M2 is size * delta^2 / 2.
    #pragma unroll
    for (int size = 1; size < 32; size *= 2) {
        const double other = __shfl_down_sync(~0u, value, size);
        const double other_m2 = __shfl_down_sync(~0u, m2, size);
        const double delta = other - value;
        value += delta * 0.5;
        m2 += other_m2 + delta * delta * (0.5 * size * per_lane);
    }
    return {value, m2, 32 * per_lane};
}

constexpr unsigned threads = 128;

// Short paths finish before the first refill poll. Give each lane four
// groups of four paths so a single warp reduction covers 512 samples.
constexpr int short_tile = 512;

template<unsigned Rows, class Process>
__global__ void simulate_short(PathRange range, unsigned steps, const Quad* table, const Quad* high,
                               Process process, Moments* partials, int stride) {
    const unsigned warp = (blockIdx.x * threads + threadIdx.x) / 32;
    if (warp >= unsigned(stride)) return;
    const auto offset = std::size_t(blockIdx.y) * ((steps + 3) / 4);
    const unsigned first = range.first + warp * short_tile + threadIdx.x % 32;
    double mean = 0, m2 = 0;
    #pragma unroll 1
    for (int group = 0; group < 4; ++group) {
        double v[4];
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const unsigned id = first + 32 * (4 * group + i);
            auto state = process.start(id);
            unsigned age = 0;
            const bool stopped = advance<Rows>(table + offset, high + offset, id, age, steps,
                                                process, state);
            v[i] = process.finish(id, state, age, stopped);
        }
        // Merge equal-sized pairs, then add the group using Welford's
        // update with weight four. Keep the second moment centred.
        const double a = v[1] - v[0], b = v[3] - v[2];
        const double x = v[0] + 0.5 * a, y = v[2] + 0.5 * b;
        const double d = y - x;
        const double avg = x + d * 0.5;
        const double delta = avg - mean;
        mean += delta * reciprocals.value[group + 1];
        m2 += 0.5 * (a * a + b * b) + d * d + 4 * delta * (avg - mean);
    }
    const Moments result = balanced(mean, m2, short_tile / 32);
    if (threadIdx.x % 32 == 0) partials[std::size_t(blockIdx.y) * stride + warp] = result;
}

template<int N, unsigned Rows, bool BlockSummary, class Process>
__global__ void simulate(PathRange range, unsigned steps, const Quad* table, const Quad* high,
                         Process process, Moments* partials, int stride) {
    // Each grid row uses a different scrambled net over the same IDs.
    table += std::size_t(blockIdx.y) * ((steps + 3) / 4);
    if constexpr (Rows > 2) high += std::size_t(blockIdx.y) * ((steps + 3) / 4);
    partials += std::size_t(blockIdx.y) * N * stride;
    const unsigned warp = (blockIdx.x * threads + threadIdx.x) / 32;
    const unsigned per_warp = BlockSummary ? 32 : max_tile;
    const unsigned offset = warp * per_warp;
    if (!BlockSummary && offset >= unsigned(range.count)) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned count = offset < unsigned(range.count)
        ? min(per_warp, unsigned(range.count) - offset) : 0;
    const unsigned first = range.first + offset;
    unsigned next = 32, age = 0, interval = poll;
    bool live = lane < count;
    unsigned id = live ? first + lane : first;
    decltype(process.start(id)) state{};
    if (live) state = process.start(id);
    Moments local[N]{};

    for (;;) {
        // After the final refill, drain without further votes.
        if (live) {
            const unsigned end = next < count ? min(age + interval, steps) : steps;
            const bool stopped = advance<Rows>(table, high, id, age, end, process, state);
            if (stopped || age == steps) {
                const auto values = process.finish(id, state, age, stopped);
                if constexpr (!BlockSummary) {
                    auto& m = local[0];
                    const double value = values;
                    const double delta = value - m.mean;
                    ++m.count;
                    m.mean += delta * reciprocals.value[m.count];
                    m.m2 += delta * (value - m.mean);
                } else {
                    if constexpr (N == 1) local[0] = {double(values), 0, 1};
                    else {
                        #pragma unroll
                        for (int k = 0; k < N; ++k) local[k] = {double(values[k]), 0, 1};
                    }
                }
                live = false;
            }
        }
        if constexpr (BlockSummary) break;
        if (next >= count) break;
        const unsigned holes = __ballot_sync(0xffffffffu, !live);
        const unsigned vacancies = __popc(holes);
        if (vacancies < 4) {
            // Sparse exits leave too few holes to refill. For medium
            // horizons with three lookup rows, finish the current wave
            // before polling again. Keep all remaining IDs in the queue.
            if (Rows == 3 && steps <= 256) interval = steps;
            continue;
        }
        // Only holes take new IDs. Survivors keep their state and age.
        const unsigned rank = __popc(holes & ((1u << lane) - 1));
        const unsigned take = min(vacancies, count - next);
        if (!live && rank < take) {
            id = first + next + rank;
            state = process.start(id);
            age = 0;
            live = true;
        }
        next += take;
    }

    using Reduce = cub::WarpReduce<Moments>;
    __shared__ typename Reduce::TempStorage storage[threads / 32];
    const unsigned w = threadIdx.x / 32;
    if constexpr (!BlockSummary) {
        const Moments result = Reduce(storage[w]).Reduce(local[0], Merge<true>{});
        if (lane == 0) partials[warp] = result;
    } else {
        // Compact the four warp summaries to one per output per block.
        // Empty warps in the last block must participate in the barrier.
        __shared__ Moments summaries[threads / 32][N];
        #pragma unroll
        for (int k = 0; k < N; ++k) {
            const Moments result = count == 32 ? balanced(local[k].mean)
                : Reduce(storage[w]).Reduce(local[k], Merge<>{});
            if (lane == 0) summaries[w][k] = result;
            if (k + 1 < N) __syncwarp();
        }
        __syncthreads();
        const unsigned k = threadIdx.x;
        if (k < N) {
            Moments result = summaries[0][k];
            #pragma unroll
            for (int j = 1; j < threads / 32; ++j)
                result = Merge<true>{}(result, summaries[j][k]);
            partials[std::size_t(k) * stride + blockIdx.x] = result;
        }
    }
}

} // namespace detail

/// Owns the sampling tables and reduction workspace on the current CUDA device.
/// Serialise launches on each engine. Keep the engine and output buffer alive
/// until the stream finishes. Check the stream for asynchronous CUDA failures.
class Engine {
    int capacity_, outputs_, replicas_;
    unsigned steps_;
    // Empty seeds mean both halves were allocated together at construction.
    // Otherwise keep the upload source alive for asynchronous or captured use.
    std::vector<std::uint64_t> seeds_;
    std::vector<detail::Basis> wide_upload_, reseed_upload_;
    std::unique_ptr<detail::Quad, decltype(&cudaFree)> table_{nullptr, cudaFree};
    std::unique_ptr<detail::Quad, decltype(&cudaFree)> upper_{nullptr, cudaFree};
    float2* bridge_;
    Moments* partials_;
    void* scratch_;
    std::size_t bytes_ = 0;

    // A refill warp and a fixed-assignment block both cover 128 IDs.
    static int summaries(int count) {
        static_assert(detail::threads == detail::max_tile);
        return 1 + (count - 1) / detail::threads;
    }

    Engine(int capacity, int steps, const std::uint64_t* seeds, int replicas, int outputs)
        : capacity_(capacity), outputs_(outputs), replicas_(replicas), steps_(steps) {
        if (outputs < 1 || outputs > 32) throw std::invalid_argument("Outputs must be in [1, 32]");
        if (capacity < 1) throw std::invalid_argument("Positive path capacity required");
        const int slots = summaries(capacity);
        const int segments = outputs * replicas;
        // The CUB segment offsets are signed 32-bit indices.
        if (slots > std::numeric_limits<int>::max() / segments)
            throw std::invalid_argument("Too many partial summaries");

        detail::validate_horizon(steps);

        // Devices without stream-ordered allocations need the full table up front.
        int lazy = 0;
        if (capacity <= 65536) {
            int device;
            detail::check(cudaGetDevice(&device));
            detail::check(cudaDeviceGetAttribute(&lazy, cudaDevAttrMemoryPoolsSupported, device));
        }
        const auto host = detail::prepare(steps, seeds, replicas, lazy ? 65535u : ~0u);
        if (lazy) seeds_.assign(seeds, seeds + replicas);
        const auto tables = table_count() * (lazy ? 1 : 2);
        const auto weights = (steps * sizeof(float2) + 255) & ~std::size_t(255);
        const auto upload = host.size() * sizeof(detail::Basis);
        // A single summary writes straight to out. Replicated engines always
        // use segmented reduction, even when the caller requests one payoff.
        const auto prefix = slots == 1 ? 0 :
            (sizeof(Moments) * segments * slots + 255) & ~std::size_t(255);
        Moments* unused = nullptr;
        if (slots > 1 && replicas == 1)
            detail::check(cub::DeviceReduce::Reduce(nullptr, bytes_, unused, unused,
                                                    slots, detail::Merge<>{}, Moments{}));
        if (slots > 1 && segments > 1) {
            std::size_t bytes = 0;
            detail::check(detail::reduce_batch(nullptr, bytes, unused, unused, slots, segments, nullptr));
            bytes_ = std::max(bytes_, bytes);
        }
        detail::Quad* data;
        detail::check(cudaMalloc(&data, tables * sizeof(*data) + weights +
                                  std::max(prefix + bytes_, upload)));
        table_.reset(data);
        bridge_ = reinterpret_cast<float2*>(data + tables);
        partials_ = reinterpret_cast<Moments*>(reinterpret_cast<unsigned char*>(bridge_) + weights);
        scratch_ = reinterpret_cast<unsigned char*>(partials_) + prefix;
        expand_basis(host, data, nullptr);
        detail::check(cudaStreamSynchronize(nullptr));
    }

    std::size_t table_count() const {
        return std::size_t((steps_ + 3) / 4) * replicas_;
    }

    void expand_basis(const std::vector<detail::Basis>& host, detail::Quad* dest,
                      cudaStream_t stream) {
        // Upload and reduction use the same workspace in stream order.
        auto* basis = reinterpret_cast<detail::Basis*>(partials_);
        detail::check(cudaMemcpyAsync(basis, host.data(), host.size() * sizeof(*basis),
                                      cudaMemcpyHostToDevice, stream));
        const bool upgrade = dest != table_.get();
        const dim3 grid(2 * ((steps_ + 3) / 4), replicas_, seeds_.empty() ? 2 : 1);
        detail::expand<<<grid, 256, 0, stream>>>(
            basis, steps_, dest, upgrade ? nullptr : bridge_, upgrade ? 2 : 0);
        detail::check(cudaGetLastError());
    }

    detail::Quad* upper_table(cudaStream_t stream) {
        if (seeds_.empty()) return table_.get() + table_count();
        if (upper_) return upper_.get();
        if (wide_upload_.empty())
            wide_upload_ = detail::prepare(steps_, seeds_.data(), seeds_.size(), ~0u);
        cudaStreamCaptureStatus capture;
        detail::check(cudaStreamIsCapturing(stream, &capture));
        detail::Quad* high;
        detail::check(cudaMallocAsync(&high, table_count() * sizeof(*high), stream));
        try {
            expand_basis(wide_upload_, high, stream);
        } catch (...) {
            cudaFreeAsync(high, stream);
            throw;
        }
        // A captured allocation belongs to the graph. It may never execute,
        // so only cache the pointer from an ordinary launch.
        if (capture == cudaStreamCaptureStatusNone) upper_.reset(high);
        return high;
    }

public:
    /// Reserve space for up to capacity paths, 1–1000 steps and 1–32 outputs.
    /// The seed selects a scrambled Sobol net. Construction synchronises the default stream.
    Engine(int capacity, int steps, std::uint64_t seed, int outputs = 1)
        : Engine(capacity, steps, &seed, 1, outputs) {}

    /// Run the same ID range for each of 1–65535 seeds. Allocate seeds.size() * N
    /// device Moments. Result r * N + k holds payoff k for seed r, both zero-based.
    static Engine replicated(int capacity, int steps, const std::vector<std::uint64_t>& seeds,
                             int outputs = 1) {
        if (seeds.empty() || seeds.size() > 65535)
            throw std::invalid_argument("Seed count must fit the CUDA grid y dimension");
        return Engine(capacity, steps, seeds.data(), int(seeds.size()), outputs);
    }

    /// Replace the scrambles without reallocating the device workspace.
    /// Finish prior work and retire graphs referencing this engine before reseeding.
    /// Launch on the same stream (or wait for it) before consuming the new tables.
    /// The upload buffer remains owned by the engine until the next reseed.
    void reseed(const std::vector<std::uint64_t>& seeds, cudaStream_t stream) {
        if (seeds.size() != std::size_t(replicas_))
            throw std::invalid_argument("Reseeding requires the original replica count");
        cudaStreamCaptureStatus capture;
        detail::check(cudaStreamIsCapturing(stream, &capture));
        if (capture != cudaStreamCaptureStatusNone)
            throw std::invalid_argument("Cannot reseed during graph capture");

        const bool narrow = !seeds_.empty() && !upper_;
        reseed_upload_ = detail::prepare(steps_, seeds.data(), seeds.size(),
                                         narrow ? 65535u : ~0u);
        if (!seeds_.empty()) seeds_ = seeds;
        wide_upload_.clear();
        expand_basis(reseed_upload_, table_.get(), stream);
        if (upper_) expand_basis(reseed_upload_, upper_.get(), stream);
    }

    /// Enqueue a scalar process with start, step and finish callbacks.
    /// Write one Moments per seed to out on the supplied stream.
    template<class Process>
    void launch(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        launch_batch<1>(range, process, out, stream);
    }

    /// Enqueue N outputs per seed using a sequential Brownian bridge.
    /// The first normal fixes the terminal sum. The process still sees steps in time order.
    template<int N = 1, class Process>
    void launch_bridge(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        launch_batch<N>(range, detail::Bridge<Process>{process, bridge_}, out, stream);
    }

    /// Enqueue N payoffs that share dynamics and stopping. N must fit the output capacity.
    /// For N > 1, finish returns N indexable values. Store N consecutive Moments per seed.
    template<int N, class Process>
    void launch_batch(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        static_assert(N >= 1 && N <= 32);
        if (N > outputs_) throw std::invalid_argument("Insufficient output capacity");
        if (!out || range.count < 1 || range.count > capacity_ ||
            range.first > ~0u - unsigned(range.count - 1))
            throw std::invalid_argument("Invalid output or path range");
        int n = summaries(range.count);
        if (n == 1) {
            dispatch<N, true>(range, process, out, 1, 1, stream);
            return;
        }
        // Use more warps for small grids. For large grids or walks of
        // at most one unrolled group, amortise the reduction over
        // four paths per lane on average.
        if constexpr (N > 1) {
            dispatch<N, true>(range, process, partials_, n, n, stream);
        } else if (steps_ <= 32 && range.count >= 131072 && range.count % detail::short_tile == 0) {
            // At this capacity both table halves are resident. The last
            // block may contain idle warps, but every active warp is full.
            n = range.count / detail::short_tile;
            constexpr int warps = detail::threads / 32;
            const dim3 grid((n + warps - 1) / warps, replicas_);
            const auto* high = table_.get() + table_count();
            if (range.first + unsigned(range.count - 1) < (1u << 24))
                detail::simulate_short<3><<<grid, detail::threads, 0, stream>>>(
                    range, steps_, table_.get(), high, process, partials_, n);
            else
                detail::simulate_short<4><<<grid, detail::threads, 0, stream>>>(
                    range, steps_, table_.get(), high, process, partials_, n);
            detail::check(cudaGetLastError());
        } else if (range.count <= detail::small_range(steps_) && steps_ > 8) {
            dispatch<1, true>(range, process, partials_, n, n, stream);
        } else {
            constexpr int per_block = detail::threads / 32;
            dispatch<1, false>(range, process, partials_, (n + per_block - 1) / per_block,
                               n, stream);
        }
        auto bytes = bytes_;
        if (N * replicas_ == 1)
            detail::check(cub::DeviceReduce::Reduce(scratch_, bytes, partials_, out, n,
                                                    detail::Merge<>{}, Moments{}, stream));
        else
            detail::check(detail::reduce_batch(scratch_, bytes, partials_, out, n, N * replicas_, stream));
    }

private:
    template<int N, bool BlockSummary, class Process>
    void dispatch(PathRange range, const Process& process, Moments* dest, int blocks,
                  int stride, cudaStream_t stream) {
        const dim3 grid(blocks, replicas_);
        const auto last = range.first + unsigned(range.count - 1);
        if (last < 65536) {
            detail::simulate<N, 2, BlockSummary><<<grid, detail::threads, 0, stream>>>(
                range, steps_, table_.get(), nullptr, process, dest, stride);
        } else {
            auto* high = upper_table(stream);
            if (last < (1u << 24))
                detail::simulate<N, 3, BlockSummary><<<grid, detail::threads, 0, stream>>>(
                    range, steps_, table_.get(), high, process, dest, stride);
            else
                detail::simulate<N, 4, BlockSummary><<<grid, detail::threads, 0, stream>>>(
                    range, steps_, table_.get(), high, process, dest, stride);
            // Pair a graph-owned allocation with a free after its last reader.
            if (!seeds_.empty() && !upper_) detail::check(cudaFreeAsync(high, stream));
        }
        detail::check(cudaGetLastError());
    }
};

} // namespace cuda_mc
