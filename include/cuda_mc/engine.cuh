#pragma once

#include "sampling.cuh"
#include "bridge.cuh"
#include <cub/device/device_reduce.cuh>
#include <cub/device/device_segmented_reduce.cuh>
#include <thrust/iterator/counting_iterator.h>
#include <thrust/iterator/transform_iterator.h>
#include <cub/warp/warp_reduce.cuh>
#include <algorithm>
#include <memory>
#include <stdexcept>

namespace cuda_mc {

struct PathRange {
    unsigned first;
    int count;
};

struct Moments {
    double mean;
    double m2;
    unsigned count;
};

namespace detail {

// A warp never owns more than this many paths, including refills.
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
            weight = double(b.count) / count;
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
constexpr int small_range = 1 << 14;

// With several outputs each lane owns one path. This avoids N online
// accumulators and gives a balanced, division-free merge for full warps.
__host__ __device__ constexpr unsigned tile(int outputs, int count) {
    return outputs == 1 && count > small_range ? max_tile : 32;
}

__device__ inline Moments balanced(double value) {
    // Each stage combines two groups of the same size. The mean weight
    // is exactly 1/2, and the cross term in M2 is size * delta^2 / 2.
    double m2 = 0;
    #pragma unroll
    for (int size = 1; size < 32; size *= 2) {
        const double other = __shfl_down_sync(~0u, value, size);
        const double other_m2 = __shfl_down_sync(~0u, m2, size);
        const double delta = other - value;
        value += delta * 0.5;
        m2 += other_m2 + delta * delta * (0.5 * size);
    }
    return {value, m2, 32};
}

constexpr unsigned threads = 128;

template<int N, bool Wide, bool BlockSummary, class Process>
__global__ void simulate(PathRange range, unsigned steps, const Quad* table,
                         Process process, Moments* partials, int stride) {
    const unsigned warp = (blockIdx.x * threads + threadIdx.x) / 32;
    const unsigned per_warp = BlockSummary ? 32 : tile(N, range.count);
    const unsigned offset = warp * per_warp;
    if (!BlockSummary && offset >= unsigned(range.count)) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned count = offset < unsigned(range.count)
        ? min(per_warp, unsigned(range.count) - offset) : 0;
    const unsigned first = range.first + offset;
    unsigned next = 32, age = 0;
    bool live = lane < count;
    unsigned id = live ? first + lane : first;
    decltype(process.start(id)) state{};
    if (live) state = process.start(id);
    Moments local[N]{};

    for (;;) {
        // Poll every 64 steps, then drain without votes after the final refill.
        if (live) {
            const unsigned end = next < count ? min(age + 64, steps) : steps;
            const bool stopped = advance<Wide>(table, id, age, end, process, state);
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
        if (vacancies < 4) continue;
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
                result = Merge<>{}(result, summaries[j][k]);
            partials[std::size_t(k) * stride + blockIdx.x] = result;
        }
    }
}

} // namespace detail

class Engine {
    int capacity_, outputs_;
    unsigned steps_;
    std::unique_ptr<detail::Quad, decltype(&cudaFree)> table_{nullptr, cudaFree};
    float2* bridge_;
    Moments* partials_;
    void* scratch_;
    std::size_t bytes_ = 0;

    static int warps(int n, int outputs) { return 1 + (n - 1) / detail::tile(outputs, n); }

public:
    Engine(int capacity, int steps, std::uint64_t seed, int outputs = 1)
        : capacity_(capacity), outputs_(outputs), steps_(steps) {
        if (outputs < 1 || outputs > 32) throw std::invalid_argument("Outputs must be in [1, 32]");
        if (capacity < 1) throw std::invalid_argument("Positive path capacity required");
        const auto host = detail::prepare(steps, seed);
        const auto quads = (host.size() + 1) / 2;
        const auto size = quads * sizeof(detail::Quad);
        const auto weights = (steps * sizeof(float2) + 255) & ~std::size_t(255);
        const auto upload = host.size() * sizeof(detail::Basis);
        // A batch writes one partial per block of 128 paths. A scalar
        // launch writes one per warp and can need more slots below the cutoff.
        static_assert(detail::threads == 128);
        const int slots = std::max(warps(capacity, 1),
                                   warps(std::min(capacity, detail::small_range), 1));
        const auto prefix = (sizeof(Moments) * outputs * slots + 255) & ~std::size_t(255);
        Moments* unused = nullptr;
        detail::check(cub::DeviceReduce::Reduce(nullptr, bytes_, unused, unused,
                                                slots, detail::Merge<>{}, Moments{}));
        if (outputs > 1) {
            std::size_t bytes = 0;
            detail::check(detail::reduce_batch(nullptr, bytes, unused, unused, slots, outputs, nullptr));
            bytes_ = std::max(bytes_, bytes);
        }
        detail::Quad* data;
        detail::check(cudaMalloc(&data, size + weights + std::max(prefix + bytes_, upload)));
        table_.reset(data);
        bridge_ = reinterpret_cast<float2*>(data + quads);
        partials_ = reinterpret_cast<Moments*>(reinterpret_cast<unsigned char*>(bridge_) + weights);
        scratch_ = reinterpret_cast<unsigned char*>(partials_) + prefix;
        // Reuse the reduction workspace for the short-lived upload.
        auto* basis = reinterpret_cast<detail::Basis*>(partials_);
        detail::check(cudaMemcpy(basis, host.data(), upload, cudaMemcpyHostToDevice));
        detail::expand<<<4 * quads, 256>>>(basis, steps_, data, bridge_);
        detail::check(cudaGetLastError());
        detail::check(cudaStreamSynchronize(nullptr));
    }

    // The engine owns one workspace. Serialise launches that share it.
    template<class Process>
    void launch(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        launch_batch<1>(range, process, out, stream);
    }

    // Conditioning changes the draw-to-step mapping.
    template<int N = 1, class Process>
    void launch_bridge(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        launch_batch<N>(range, detail::Bridge<Process>{process, bridge_}, out, stream);
    }

    // For N > 1, finish returns N indexable values and out holds N summaries.
    template<int N, class Process>
    void launch_batch(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        static_assert(N >= 1 && N <= 32);
        if (N > outputs_) throw std::invalid_argument("Insufficient output capacity");
        if (!out || range.count < 1 || range.count > capacity_ ||
            range.first > ~0u - unsigned(range.count - 1))
            throw std::invalid_argument("Invalid output or path range");
        const int num_warps = warps(range.count, N);
        constexpr int per_block = detail::threads / 32;
        const int blocks = (num_warps + per_block - 1) / per_block;
        // One block can write its final summary straight to the caller.
        // Keep block barriers out of the general scalar kernel.
        const int n = N == 1 ? num_warps : blocks;
        if (blocks == 1) {
            dispatch<N, true>(range, process, out, 1, 1, stream);
            return;
        }
        dispatch<N, (N > 1)>(range, process, partials_, blocks, n, stream);
        auto bytes = bytes_;
        if constexpr (N == 1)
            detail::check(cub::DeviceReduce::Reduce(scratch_, bytes, partials_, out, n,
                                                    detail::Merge<>{}, Moments{}, stream));
        else
            detail::check(detail::reduce_batch(scratch_, bytes, partials_, out, n, N, stream));
    }

private:
    template<int N, bool BlockSummary, class Process>
    void dispatch(PathRange range, const Process& process, Moments* dest, int blocks,
                  int stride, cudaStream_t stream) {
        // Only row zero contains the shift, so row three contributes
        // zero if every path ID fits in three bytes.
        if (range.first + unsigned(range.count - 1) < (1u << 24))
            detail::simulate<N, false, BlockSummary><<<blocks, detail::threads, 0, stream>>>(
                range, steps_, table_.get(), process, dest, stride);
        else
            detail::simulate<N, true, BlockSummary><<<blocks, detail::threads, 0, stream>>>(
                range, steps_, table_.get(), process, dest, stride);
        detail::check(cudaGetLastError());
    }
};

} // namespace cuda_mc
