// Compare random sources at a fixed schedule. For independent centred unit
// increments and bounded stopping time T, E[X_T] = 0 and E[X_T^2 - T] = 0.
// Across-seed variation captures dependence between paths within each run.
#include <cuda_mc/engine.cuh>
#include <cuda_mc/moments.cuh>
#include <cuda_mc/normal.cuh>
#include <cuda_mc/philox.cuh>

#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace {

constexpr int paths = 1 << 19;
constexpr int horizon = 252;
constexpr int repeats = 101;
constexpr int warmups = 3;

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class Source>
struct Walk {
    std::uint64_t seed;
    float floor;
    struct State {
        cuda_mc::NormalStream<Source> rng;
        float x;
    };
    __device__ State start(unsigned id) const {
        return {cuda_mc::NormalStream<Source>::start(seed, id), 0};
    }
    __device__ bool step(State& state, unsigned) const {
        state.x += state.rng.next();
        return state.x < floor;
    }
};

struct Residual {
    float* values;
    template<class State>
    __device__ void operator()(unsigned id, const State& state, unsigned steps, bool) const {
        values[id] = (state.x * state.x - steps) / horizon;
    }
};

template<class Source>
void run(std::uint64_t seed, float floor, float* values) {
    check(cuda_mc::launch<cuda_mc::Refill<>>(paths, horizon, Walk<Source>{seed, floor},
                                              Residual{values}));
}

struct Trial {
    const char* name;
    decltype(&run<cuda_mc::Philox>) simulate;
    std::array<float, repeats> ms{};
    double sum = 0;
    double squares = 0;

    void report() {
        std::sort(ms.begin(), ms.end());
        const double mean = sum / repeats;
        const double sd = std::sqrt((squares - sum * mean) / (repeats - 1));
        std::printf("%10s  %.3f ms [%.3f, %.3f]  mean %+.6g  SD %.6g  RMSE %.6g\n",
                    name, ms[repeats / 2], ms.front(), ms.back(), mean, sd,
                    std::sqrt(squares / repeats));
    }
};

} // namespace

int main() {
    float* values;
    cuda_mc::Moments* result;
    void* scratch;
    std::size_t bytes = 0;
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    check(cudaMalloc(&values, paths * sizeof(float)));
    check(cudaMalloc(&result, sizeof(cuda_mc::Moments)));
    check(cuda_mc::reduce_moments(values, paths, result, nullptr, bytes));
    check(cudaMalloc(&scratch, bytes));

    std::printf("%d paths, %d steps, %d seeds, target 0\n", paths, horizon, repeats);
    for (float floor : {-0.5f, -4.f, -1000.f}) {
        std::array trials{
            Trial{"Sobol 8", run<cuda_mc::Sobol<8>>},
            Trial{"Sobol 32", run<cuda_mc::Sobol<32>>},
            Trial{"Philox", run<cuda_mc::Philox>}
        };
        for (int i = 0; i < repeats + warmups; ++i) {
            const auto seed = 0x83d9e781ULL + i * 0x9e3779b97f4a7c15ULL;
            for (std::size_t j = 0; j < trials.size(); ++j) {
                auto& t = trials[(i + j) % trials.size()];
                check(cudaEventRecord(start));
                t.simulate(seed, floor, values);
                check(cuda_mc::reduce_moments(values, paths, result, scratch, bytes));
                check(cudaEventRecord(end));
                cuda_mc::Moments host;
                check(cudaMemcpy(&host, result, sizeof(host), cudaMemcpyDeviceToHost));
                if (host.count != paths || !std::isfinite(host.mean)) return 1;
                if (i < warmups) continue;
                check(cudaEventElapsedTime(&t.ms[i - warmups], start, end));
                t.sum += host.mean;
                t.squares += host.mean * host.mean;
            }
        }
        std::printf("\nfloor=%g\n", floor);
        for (auto& t : trials) t.report();
    }

    check(cudaFree(scratch));
    check(cudaFree(result));
    check(cudaFree(values));
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
}
