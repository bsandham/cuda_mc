#pragma once

#include "engine.cuh"
#include "moments.cuh"
#include <cub/warp/warp_reduce.cuh>

namespace cuda_mc {
namespace detail {

// Each thread owns its accumulator across all refills. Only the path state
// is reset on admission. No collective runs inside a divergent callback.
template<class Project>
struct Accumulate {
    const Project& project;
    Moments& total;

    template<class State>
    __device__ void operator()(unsigned id, const State& state, unsigned steps, bool stopped) const {
        const double value = project(id, state, steps, stopped);
        const double delta = value - total.mean;
        ++total.count;
        total.mean += delta / total.count;
        total.m2 += delta * (value - total.mean);
    }
};

template<class Schedule, class Process, class Project>
__global__ void simulate_moments(PathRange range, unsigned horizon, Process process,
                                 Project project, Moments* partials) {
    const unsigned warp = (blockIdx.x * threads + threadIdx.x) / 32;
    if (warp >= warp_count<Schedule>(range.count)) return;

    Moments local{};
    run_tile<Schedule, false>(warp, range, horizon, process,
                              Accumulate<Project>{project, local}, nullptr);

    // Even the empty lanes of the last warp contribute the merge identity.
    using Reduce = cub::WarpReduce<Moments>;
    __shared__ typename Reduce::TempStorage storage[threads / 32];
    const Moments result = Reduce(storage[threadIdx.x / 32]).Reduce(local, Merge{});
    if ((threadIdx.x & 31) == 0) partials[warp] = result;
}

} // namespace detail

// Return one Moments record for a scalar projection of each finished path.
// Query with null scratch, then pass a cudaMalloc allocation of that size.
// The output and scratch must be disjoint and valid until the stream finishes.
template<class Schedule, class Process, class Project>
cudaError_t launch_moments(PathRange range, int horizon, Process process, Project project,
                           Moments* out, void* scratch, std::size_t& bytes,
                           cudaStream_t stream = nullptr) {
    if (!range.valid() || horizon <= 0) return cudaErrorInvalidValue;
    const int warps = warp_count<Schedule>(range.count);
    // Keep the start of CUB's workspace aligned like a fresh device allocation.
    const std::size_t prefix = (sizeof(Moments) * warps + 255) & ~std::size_t(255);
    auto* partials = static_cast<Moments*>(scratch);
    std::size_t temp = 0;
    auto status = cub::DeviceReduce::Reduce(nullptr, temp, partials, out, warps,
                                            detail::Merge{}, Moments{}, stream);
    if (status != cudaSuccess) return status;
    const auto capacity = scratch ? bytes : 0;
    bytes = prefix + temp;
    if (!scratch) return cudaSuccess;
    if (!out || capacity < bytes) return cudaErrorInvalidValue;

    const auto blocks = detail::blocks_for<Schedule>(range.count);
    detail::simulate_moments<Schedule><<<blocks, detail::threads, 0, stream>>>(
        range, horizon, process, project, partials);
    status = cudaGetLastError();
    if (status != cudaSuccess) return status;
    auto* workspace = static_cast<unsigned char*>(scratch) + prefix;
    return cub::DeviceReduce::Reduce(workspace, temp, partials, out, warps,
                                     detail::Merge{}, Moments{}, stream);
}

} // namespace cuda_mc
