#include <cuda_mc/engine.cuh>
#include <cuda_mc/normal.cuh>

#include <algorithm>
#include <array>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <numeric>
#include <vector>

namespace gpu = cuda_mc;

namespace {

constexpr int max_paths = 1 << 22;
constexpr int horizon = 252;
constexpr int repeats = 11;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

struct Walk {
    float floor;
    struct State {
        gpu::NormalStream<> rng;
        float x;
    };
    __device__ State start(unsigned id) const { return {gpu::NormalStream<>::start(42, id), 0}; }
    __device__ bool step(State& s, unsigned) const {
        s.x += s.rng.next();
        return s.x < floor;
    }
};

struct Result {
    float x;
    unsigned steps;
};

struct Store {
    Result* results;
    __device__ void operator()(unsigned id, const Walk::State& s, unsigned steps, bool) const {
        results[id] = {s.x, steps};
    }
};

template<class Schedule>
void run(int paths, float floor, Store store, std::uint64_t* issued) {
    check(gpu::launch<Schedule>(paths, horizon, Walk{floor}, store, nullptr, issued));
}

// Independent fixed-lane comparator with two steps per Box-Muller call.
// Give this kernel the compile-time horizon and no general scheduler.
template<bool Measure>
__global__ void direct(int paths, float floor, Store store, std::uint64_t* issued) {
    static_assert(horizon % 2 == 0);
    const unsigned id = blockIdx.x * blockDim.x + threadIdx.x;
    unsigned steps = 0;
    if (id < paths) {
        auto rng = gpu::Sobol<>::start(42, id);
        float x = 0;
        #pragma unroll 2
        for (unsigned j = 0; j < horizon / 2; ++j) {
            const float2 pair = gpu::normal_pair(rng.words(j));
            x += pair.x;
            ++steps;
            if (x < floor) break;
            x += pair.y;
            ++steps;
            if (x < floor) break;
        }
        store.results[id] = {x, steps};
    }
    if constexpr (Measure) {
        const unsigned n = __reduce_max_sync(0xffffffffu, steps);
        if (id < paths && !(id & 31)) issued[id / 32] = 32 * n;
    }
}

void baseline(int paths, float floor, Store store, std::uint64_t* issued) {
    const int blocks = (paths + 127) / 128;
    if (issued) direct<true><<<blocks, 128>>>(paths, floor, store, issued);
    else direct<false><<<blocks, 128>>>(paths, floor, store, issued);
    check(cudaGetLastError());
}

struct Trial {
    const char* name;
    decltype(&run<gpu::Fixed>) simulate;
    unsigned tile;
    std::array<float, repeats> ms{};
    std::uint64_t slots = 0;
};

template<class Schedule>
Trial trial(const char* name) {
    return {name, run<Schedule>, Schedule::paths_per_warp};
}

void benchmark(int paths, float floor, Store output, std::uint64_t* issued,
               cudaEvent_t begin, cudaEvent_t end) {
    std::array trials{
        Trial{"direct", baseline, 32},
        trial<gpu::Fixed>("fixed"),
        trial<gpu::Refill<1, 1>>("eager"),
        trial<gpu::Refill<>>("adaptive"),
        trial<gpu::Refill<4, 8, 128>>("small tile")
    };

    std::vector<Result> reference(paths), current(paths);
    std::uint64_t live = 0;
    const auto bytes = paths * sizeof(Result);
    for (auto& t : trials) {
        check(cudaMemset(output.results, 0, bytes));
        t.simulate(paths, floor, output, issued);
        std::vector<std::uint64_t> work((paths + t.tile - 1) / t.tile);
        check(cudaMemcpy(work.data(), issued, work.size() * sizeof(*issued), cudaMemcpyDeviceToHost));
        t.slots = std::accumulate(work.begin(), work.end(), std::uint64_t{0});
        if (&t == &trials.front()) {
            check(cudaMemcpy(reference.data(), output.results, bytes, cudaMemcpyDeviceToHost));
            for (auto r : reference) live += r.steps;
        }
        // Check both specialisations. The timed kernel omits work counters.
        for (bool measured : {true, false}) {
            if (!measured) {
                check(cudaMemset(output.results, 0, bytes));
                t.simulate(paths, floor, output, nullptr);
            }
            check(cudaMemcpy(current.data(), output.results, bytes, cudaMemcpyDeviceToHost));
            if (t.slots < live || std::memcmp(current.data(), reference.data(), bytes)) {
                std::fprintf(stderr, "%s failed parity or work check\n", t.name);
                std::exit(1);
            }
        }
    }

    for (int rep = -3; rep < repeats; ++rep) {
        for (int i = 0; i < static_cast<int>(trials.size()); ++i) {
            auto& t = trials[(i + rep + 3) % trials.size()];
            check(cudaEventRecord(begin));
            t.simulate(paths, floor, output, nullptr);
            check(cudaEventRecord(end));
            check(cudaEventSynchronize(end));
            if (rep >= 0) check(cudaEventElapsedTime(&t.ms[rep], begin, end));
        }
    }
    std::printf("\n%d paths, floor=%g, mean steps %.2f\n", paths, floor, double(live) / paths);
    for (auto& t : trials) {
        std::sort(t.ms.begin(), t.ms.end());
        const double ms = t.ms[repeats / 2];
        std::printf("%10s  %7.3f ms [%7.3f, %7.3f]  %6.2f%% live  %6.1f Mpaths/s  %.2fx\n",
                    t.name, ms, t.ms.front(), t.ms.back(), 100.0 * live / t.slots,
                    paths / (1.e3 * ms), trials.front().ms[repeats / 2] / ms);
    }
}

} // namespace

int main() {
    cudaDeviceProp props{};
    check(cudaGetDeviceProperties(&props, 0));
    std::printf("%s, %d steps, %d repeats\n", props.name, horizon, repeats);
    Result* output;
    std::uint64_t* issued;
    cudaEvent_t begin, end;
    check(cudaEventCreate(&begin));
    check(cudaEventCreate(&end));
    check(cudaMalloc(&output, max_paths * sizeof(Result)));
    check(cudaMalloc(&issued, gpu::warp_count<gpu::Fixed>(max_paths) * sizeof(*issued)));
    for (int n : {100000, max_paths})
        for (float floor : {-0.5f, -4.f, -1000.f})
            benchmark(n, floor, Store{output}, issued, begin, end);
    check(cudaFree(issued));
    check(cudaFree(output));
    check(cudaEventDestroy(begin));
    check(cudaEventDestroy(end));
}
