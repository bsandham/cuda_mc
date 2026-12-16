#pragma once

#include <cstddef>
#include <cub/device/device_reduce.cuh>
#include <thrust/iterator/transform_iterator.h>

namespace cuda_mc {

// Reduce the ID-indexed array independently of warp admissions. Keep FP64
// work out of the transition loop and avoid contended floating-point atomics.
struct Moments {
    double mean;
    double m2;
    unsigned count;
};

namespace detail {

struct Sample {
    __host__ __device__ Moments operator()(double value) const {
        return {value, 0, 1};
    }
};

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

} // namespace detail

// CUB's two-call convention: query bytes with scratch == nullptr, then reuse
// the same allocation for subsequent reductions on the same stream.
template<class Input>
cudaError_t reduce_moments(Input samples, int paths, Moments* out, void* scratch,
                           std::size_t& bytes, cudaStream_t stream = nullptr) {
    if (paths <= 0) return cudaErrorInvalidValue;
    const auto input = thrust::make_transform_iterator(samples, detail::Sample{});
    return cub::DeviceReduce::Reduce(scratch, bytes, input, out, paths,
                                     detail::Merge{}, Moments{}, stream);
}

} // namespace cuda_mc
