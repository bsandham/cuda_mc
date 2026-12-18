#pragma once

#include <cuda_runtime.h>
#include <utility>

namespace cuda_mc::detail {

// Sequential Brownian bridge on an equally spaced grid. The first normal
// fixes the terminal sum. With m increments left and sum R, the next one
// is N(R/m, (m-1)/m). The final increment is completely determined.
template<class Process>
struct Bridge {
    Process process;
    unsigned steps;

    struct State {
        decltype(std::declval<Process&>().start(0u)) inner;
        float remaining;
    };

    __device__ State start(unsigned id) { return {process.start(id), 0}; }

    __device__ bool step(State& state, unsigned age, float z) {
        if (age == 0) {
            state.remaining = sqrtf(float(steps)) * z;
            return false;
        }
        const float inv = 1.f / float(steps - age + 1);
        const float x = __fmaf_rn(sqrtf(1.f - inv), z, state.remaining * inv);
        state.remaining -= x;
        return process.step(state.inner, age - 1, x);
    }

    __device__ auto finish(unsigned id, State& state, unsigned draws, bool stopped) {
        // The endpoint drew one normal before any model step. Only surviving
        // paths consume the residual, including a one-step horizon.
        unsigned age = draws - 1;
        if (!stopped) stopped = process.step(state.inner, age++, state.remaining);
        return process.finish(id, state.inner, age, stopped);
    }
};

} // namespace cuda_mc::detail
