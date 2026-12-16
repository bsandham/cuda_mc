#pragma once

#include "sobol.hpp"
#include <cub/device/device_reduce.cuh>
#include <cub/warp/warp_reduce.cuh>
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

struct Merge {
    __host__ __device__ Moments operator()(Moments a, Moments b) const {
        if (a.count == 0) return b;
        if (b.count == 0) return a;
        const unsigned count = a.count + b.count;
        const double delta = b.mean - a.mean;
        const double weight = double(b.count) / count;
        return {a.mean + delta * weight,
                a.m2 + b.m2 + delta * delta * a.count * weight, count};
    }
};

inline void check(cudaError_t status) {
    if (status != cudaSuccess) throw std::runtime_error(cudaGetErrorString(status));
}

__host__ __device__ inline uint2 words(const Pair& pair, unsigned id) {
    const auto& row = pair.words;
    const auto bits = row[0][id & 255] ^ row[1][(id >> 8) & 255]
                    ^ row[2][(id >> 16) & 255] ^ row[3][id >> 24];
    return make_uint2(unsigned(bits), unsigned(bits >> 32));
}

__device__ inline float2 normal_pair(uint2 w) {
    // Centre the 23-bit cells and fold the phase into [-pi/2, pi/2].
    const float u = (w.x >> 9) * 0x1p-23f + 0x1p-24f;
    const int cells = static_cast<int>((w.y >> 8) & 0x007ffffe);
    const float theta = (0x003fffff - cells) * (6.2831853071795864f * 0x1p-24f);
    // The hardware log has absolute error near one. Use the first two
    // terms of -2 log(1-d) there to avoid magnifying it in the square root.
    const float d = 1.0f - u;
    const float radius = sqrtf(d < 0x1p-9f ? d * (2.0f + d) : -2.0f * __logf(u));
    float sine, cosine;
    __sincosf(theta, &sine, &cosine);
    const float r = __uint_as_float(__float_as_uint(radius) ^ (w.y & 0x80000000u));
    // Round before the model update, even when that update can fuse.
    return {__fmul_rn(r, sine), __fmul_rn(r, cosine)};
}

constexpr unsigned tile = 128;
constexpr unsigned threads = 128;

template<class Process>
__global__ void simulate(PathRange range, unsigned steps, const Pair* table,
                         Process process, Moments* partials) {
    const unsigned warp = (blockIdx.x * threads + threadIdx.x) / 32;
    const unsigned offset = warp * tile;
    if (offset >= unsigned(range.count)) return;
    const unsigned lane = threadIdx.x % 32;
    const unsigned count = min(tile, unsigned(range.count) - offset);
    const unsigned first = range.first + offset;
    unsigned next = 32, age = 0;
    bool live = lane < count;
    unsigned id = live ? first + lane : first;
    decltype(process.start(id)) state{};
    if (live) state = process.start(id);
    Moments local{};

    for (;;) {
        // Poll every four pairs, then drain without votes after the final refill.
        if (live) {
            const unsigned end = next < count ? min(age + 8, steps) : steps;
            while (age < end) {
                const float2 z = normal_pair(words(table[age / 2], id));
                bool stopped = process.step(state, age++, z.x);
                if (!stopped && age < steps) stopped = process.step(state, age++, z.y);
                if (stopped || age == steps) {
                    const double value = process.finish(id, state, age, stopped);
                    const double delta = value - local.mean;
                    ++local.count;
                    local.mean += delta / local.count;
                    local.m2 += delta * (value - local.mean);
                    live = false;
                    break;
                }
            }
        }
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
    const Moments result = Reduce(storage[threadIdx.x / 32]).Reduce(local, Merge{});
    if (lane == 0) partials[warp] = result;
}

} // namespace detail

class Engine {
    int capacity_;
    unsigned steps_;
    std::unique_ptr<detail::Pair, decltype(&cudaFree)> table_{nullptr, cudaFree};
    Moments* partials_;
    void* scratch_;
    std::size_t bytes_ = 0;

    static int warps(int n) { return 1 + (n - 1) / detail::tile; }

public:
    Engine(int capacity, int steps, std::uint64_t seed) : capacity_(capacity), steps_(steps) {
        if (capacity < 1) throw std::invalid_argument("Positive path capacity required");
        const auto host = detail::prepare(steps, seed);
        const auto size = host.size() * sizeof(detail::Pair);
        const auto prefix = (sizeof(Moments) * warps(capacity) + 255) & ~std::size_t(255);
        Moments* unused = nullptr;
        detail::check(cub::DeviceReduce::Reduce(nullptr, bytes_, unused, unused,
                                                warps(capacity), detail::Merge{}, Moments{}));
        detail::Pair* data;
        detail::check(cudaMalloc(&data, size + prefix + bytes_));
        table_.reset(data);
        partials_ = reinterpret_cast<Moments*>(data + host.size());
        scratch_ = reinterpret_cast<unsigned char*>(partials_) + prefix;
        detail::check(cudaMemcpy(data, host.data(), size, cudaMemcpyHostToDevice));
        detail::check(cudaStreamSynchronize(nullptr));
    }

    // The engine owns one workspace. Serialise launches that share it.
    template<class Process>
    void launch(PathRange range, Process process, Moments* out, cudaStream_t stream) {
        if (!out || range.count < 1 || range.count > capacity_ ||
            range.first > ~0u - unsigned(range.count - 1))
            throw std::invalid_argument("Invalid output or path range");
        const int n = warps(range.count);
        constexpr int per_block = detail::threads / 32;
        detail::simulate<<<(n + per_block - 1) / per_block, detail::threads, 0, stream>>>(
            range, steps_, table_.get(), process, partials_);
        detail::check(cudaGetLastError());
        auto bytes = bytes_;
        detail::check(cub::DeviceReduce::Reduce(scratch_, bytes, partials_, out, n,
                                                detail::Merge{}, Moments{}, stream));
    }
};

} // namespace cuda_mc
