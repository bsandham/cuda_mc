// For centred, independent unit-variance increments and bounded stopping
// time T, E[X_T^2 - T] = 0. Compare the errors of independent run means.
#include <cuda_mc/fused.cuh>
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
using Schedule = cuda_mc::Refill<>;
using Times = std::array<float, repeats>;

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
    template<class State>
    __device__ float operator()(unsigned, const State& state, unsigned steps, bool) const {
        return __fmaf_rn(state.x, state.x, -float(steps)) / horizon;
    }
};

struct Store {
    float* values;
    template<class State>
    __device__ void operator()(unsigned id, const State& state, unsigned steps, bool stopped) const {
        values[id] = Residual{}(id, state, steps, stopped);
    }
};

struct Buffers {
    float* values;
    cuda_mc::Moments* result;
    void* scratch;
    std::size_t indexed_bytes = 0, fused_bytes = 0;
};

template<class Source>
void run(std::uint64_t seed, float floor, Buffers& b, bool fused) {
    const Walk<Source> walk{seed, floor};
    if (fused) {
        check(cuda_mc::launch_moments<Schedule>({0, paths}, horizon, walk, Residual{},
                                                b.result, b.scratch, b.fused_bytes));
    } else {
        check(cuda_mc::launch<Schedule>(paths, horizon, walk, Store{b.values}));
        check(cuda_mc::reduce_moments(b.values, paths, b.result, b.scratch, b.indexed_bytes));
    }
}

struct Trial {
    const char* name;
    decltype(&run<cuda_mc::Philox>) simulate;
    Times times[2]{};
    double sum = 0;
    double squares = 0;

    void report() {
        const double mean = sum / repeats;
        const double sd = std::sqrt((squares - sum * mean) / (repeats - 1));
        std::printf("%10s  mean %+.6g  SD %.6g  RMSE %.6g\n", name, mean, sd,
                    std::sqrt(squares / repeats));
        for (int f = 0; f < 2; ++f) {
            auto& ms = times[f];
            std::sort(ms.begin(), ms.end());
            std::printf("  %8s  %.3f ms [%.3f, %.3f]\n", f ? "fused" : "indexed",
                        ms[repeats / 2], ms.front(), ms.back());
        }
    }
};

} // namespace

int main() {
    Buffers b{};
    cudaEvent_t start, end;
    check(cudaEventCreate(&start));
    check(cudaEventCreate(&end));
    check(cudaMalloc(&b.values, paths * sizeof(float)));
    check(cudaMalloc(&b.result, sizeof(cuda_mc::Moments)));
    check(cuda_mc::reduce_moments(b.values, paths, b.result, nullptr, b.indexed_bytes));
    check(cuda_mc::launch_moments<Schedule>({0, paths}, horizon, Walk<cuda_mc::Sobol<>>{},
                                            Residual{}, b.result, nullptr, b.fused_bytes));
    check(cudaMalloc(&b.scratch, std::max(b.indexed_bytes, b.fused_bytes)));

    std::printf("%d paths, %d steps, %d seeds, target 0\n", paths, horizon, repeats);
    std::printf("Temporary bytes: %zu indexed, %zu fused\n",
                paths * sizeof(float) + b.indexed_bytes, b.fused_bytes);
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
                cuda_mc::Moments result[2];
                for (int k = 0; k < 2; ++k) {
                    const int f = (i + k) % 2;
                    check(cudaEventRecord(start));
                    t.simulate(seed, floor, b, f);
                    check(cudaEventRecord(end));
                    check(cudaMemcpy(&result[f], b.result, sizeof(result[f]), cudaMemcpyDeviceToHost));
                    if (i >= warmups)
                        check(cudaEventElapsedTime(&t.times[f][i - warmups], start, end));
                }
                const auto& a = result[0];
                const auto& other = result[1];
                if (a.count != paths || other.count != paths ||
                    !(std::abs(a.mean - other.mean) < 1e-11) ||
                    !(std::abs(a.m2 - other.m2) < 1e-10 * std::max(1., a.m2))) {
                    std::fprintf(stderr, "%s: reduction mismatch on run %d, floor %g\n", t.name, i, floor);
                    return 1;
                }
                if (i < warmups) continue;
                t.sum += a.mean;
                t.squares += a.mean * a.mean;
            }
        }
        std::printf("\nfloor=%g\n", floor);
        for (auto& t : trials) t.report();
    }

    check(cudaFree(b.scratch));
    check(cudaFree(b.result));
    check(cudaFree(b.values));
    check(cudaEventDestroy(end));
    check(cudaEventDestroy(start));
}
