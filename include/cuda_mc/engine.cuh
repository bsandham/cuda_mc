#pragma once

#include <cuda_runtime.h>
#include <cstdint>

#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ < 800
#error "cuda_mc diagnostics require SM 80 or newer"
#endif

namespace cuda_mc {

// Fixed gives each thread a single path. Refill gives a warp a contiguous
// tile and keeps survivors in place, compacting only the vacant lane IDs.
struct Fixed {
    static constexpr unsigned paths_per_warp = 32;
};

template<unsigned MinVacancies = 4, unsigned Interval = 8, unsigned PathsPerWarp = 512>
struct Refill {
    static_assert(MinVacancies >= 1 && MinVacancies <= 32);
    static_assert(Interval >= 1 && PathsPerWarp >= 32);
    static constexpr unsigned threshold = MinVacancies;
    static constexpr unsigned interval = Interval;
    static constexpr unsigned paths_per_warp = PathsPerWarp;
};

namespace detail {

constexpr unsigned threads = 128;
constexpr unsigned full = 0xffffffffu;

// Each path owns [0, horizon). A stop on the last transition takes precedence
// over maturity. Only the scheduler polls at intervals, never the path.
template<class Process, class State, class Emit>
__device__ __forceinline__ bool advance(const Process& process, const Emit& emit,
                                        State& state, unsigned id, unsigned& age,
                                        unsigned end, unsigned horizon) {
    bool stopped = false;
    #pragma unroll 4
    while (age < end) {
        stopped = process.step(state, age);
        ++age;
        if (stopped) break;
    }
    const bool done = stopped || age == horizon;
    if (done) emit(id, state, age, stopped);
    return done;
}

template<class Schedule, bool Measure, class Process, class Emit>
__global__ void simulate(unsigned paths, unsigned horizon, Process process, Emit emit,
                         std::uint64_t* issued) {
    const unsigned lane = threadIdx.x & 31;
    const unsigned warp = (blockIdx.x * threads + threadIdx.x) / 32;
    constexpr unsigned tile = Schedule::paths_per_warp;
    if (warp > (paths - 1) / tile) return;  // uniform across the warp
    const unsigned first = warp * tile;
    const unsigned count = min(paths - first, tile);
    unsigned id = first + lane;
    unsigned age = 0;
    bool live = lane < count;
    decltype(process.start(id)) state{};
    if (live) state = process.start(id);

    std::uint64_t rounds = 0;
    if constexpr (tile > 32) {
        unsigned next = 32;
        while (next < count) {
            const unsigned before = age;
            if (live) {
                const unsigned end = age + min(Schedule::interval, horizon - age);
                live = !advance(process, emit, state, id, age, end, horizon);
            }
            if constexpr (Measure) rounds += __reduce_max_sync(full, age - before);

            const unsigned holes = __ballot_sync(full, !live);
            const unsigned vacancies = __popc(holes);
            if (vacancies < Schedule::threshold) continue;

            // A prefix sum over the holes issues consecutive IDs. The warp
            // shares a cursor without shared memory, atomics or state shuffles.
            const unsigned take = min(vacancies, count - next);
            const unsigned rank = __popc(holes & ((1u << lane) - 1));
            if (!live && rank < take) {
                id = first + next + rank;
                age = 0;
                state = process.start(id);
                live = true;
            }
            next += take;
        }
    }

    // No admissions left. Let each thread drain without more scheduler votes.
    const unsigned before = age;
    if (live) advance(process, emit, state, id, age, horizon, horizon);
    if constexpr (Measure) {
        rounds += __reduce_max_sync(full, age - before);
        if (lane == 0) issued[warp] = 32 * rounds;
    }
}

} // namespace detail

template<class Schedule>
constexpr unsigned warp_count(unsigned paths) {
    return paths == 0 ? 0 : 1 + (paths - 1) / Schedule::paths_per_warp;
}

// Asynchronous launch. Process and Emit are device policies passed
// by value. Optional diagnostics write one issued lane-step count per warp.
template<class Schedule, class Process, class Emit>
cudaError_t launch(int paths, int horizon, Process process, Emit emit,
                   cudaStream_t stream = nullptr, std::uint64_t* issued = nullptr) {
    if (paths <= 0 || horizon <= 0) return cudaErrorInvalidValue;
    constexpr unsigned warps = detail::threads / 32;
    const unsigned blocks = (warp_count<Schedule>(paths) + warps - 1) / warps;
    if (issued)
        detail::simulate<Schedule, true><<<blocks, detail::threads, 0, stream>>>(
            paths, horizon, process, emit, issued);
    else
        detail::simulate<Schedule, false><<<blocks, detail::threads, 0, stream>>>(
            paths, horizon, process, emit, nullptr);
    return cudaGetLastError();
}

} // namespace cuda_mc
