#include <cuda_mc/engine.cuh>
#include <cuda/std/array>
#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace gpu = cuda_mc;
using gpu::detail::check;

#define REQUIRE(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)

constexpr std::uint64_t seed = 0x917354b601234567ULL;

template<class T>
struct Buffer {
    T* data;
    explicit Buffer(unsigned n) { check(cudaMallocManaged(&data, n * sizeof(T))); }
    ~Buffer() { check(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T& operator[](unsigned i) { return data[i]; }
};

// Independent scalar reconstruction from the CPU basis.
uint2 reference(const gpu::detail::Basis& basis, unsigned id) {
    auto bits = basis.shift;
    for (int b = 0; b < 32; ++b)
        if (id & (1u << b)) bits ^= basis.delta[b];
    return {unsigned(bits), unsigned(bits >> 32)};
}

__global__ void sample(const gpu::detail::Quad* table, uint2* words, float2* normals) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned id = i * 0x9e3779b9u;
    const auto w = gpu::detail::words<4>(table, table + 250, (i % 500) / 2, id);
    words[i] = i % 2 ? uint2{w.z, w.w} : uint2{w.x, w.y};
    normals[i] = gpu::detail::normal_pair(words[i]);
}

// Sweep every radius cell against the original CUDA math path.
__global__ void check_radii(unsigned* mismatches) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const float u = i * 0x1p-23f + 0x1p-24f;
    const float d = 1.0f - u;
    const float radius = sqrtf(d < 0x1p-9f ? d * (2.0f + d) : -2.0f * __logf(u));
    if (radius != gpu::detail::normal_radius(u)) atomicAdd(mismatches, 1u);
}

void test_samples() {
    Buffer<unsigned> mismatches(1);
    mismatches[0] = 0;
    check_radii<<<(1 << 23) / 128, 128>>>(mismatches.data);
    check(cudaDeviceSynchronize());
    REQUIRE(mismatches[0] == 0);

    const auto host = gpu::detail::prepare(1000, seed);
    Buffer<gpu::detail::Basis> basis(500);
    Buffer<gpu::detail::Quad> table(500);
    std::copy(host.begin(), host.end(), basis.data);
    Buffer<float2> bridge(1000);
    gpu::detail::expand<<<dim3(500, 1, 2), 256>>>(basis.data, 1000, table.data, bridge.data);
    constexpr unsigned draws = 1 << 18;
    Buffer<uint2> words(draws);
    Buffer<float2> normals(draws);
    sample<<<draws / 128, 128>>>(table.data, words.data, normals.data);
    check(cudaDeviceSynchronize());
    REQUIRE(bridge[0].x == std::sqrt(1000.f));
    for (unsigned i = 1; i < 1000; ++i) {
        const float inv = 1.f / (1001 - i);
        REQUIRE(bridge[i].x == inv && bridge[i].y == std::sqrt(1.f - inv));
    }
    for (unsigned i = 0; i < draws; ++i) {
        const unsigned id = i * 0x9e3779b9u;
        const auto expected = reference(host[i % 500], id);
        REQUIRE(words[i].x == expected.x && words[i].y == expected.y);
        const double u = ((words[i].x >> 9) + 0.5) * 0x1p-23;
        const double v = ((words[i].y >> 9) + 0.5) * 0x1p-23;
        const double r = std::sqrt(-2 * std::log(u));
        const double theta = 6.283185307179586 * v;
        REQUIRE(std::abs(normals[i].x - r * std::cos(theta)) < 2.e-6);
        REQUIRE(std::abs(normals[i].y - r * std::sin(theta)) < 2.e-6);
    }
}

__host__ __device__ unsigned lifetime(unsigned id) {
    return id % 7 == 1 ? 1001 : 1 + id % 101;
}

struct Record {
    unsigned visits, steps, stopped;
    float sum;
};

struct Walk {
    unsigned first;
    Record* records;
    struct State { unsigned id; float sum; };

    __device__ State start(unsigned id) const { return {id, 0}; }
    __device__ bool step(State& s, unsigned age, float z) const {
        s.sum += z;
        return age + 1 == lifetime(s.id);
    }
    __device__ double finish(unsigned id, State s, unsigned steps, bool stopped) const {
        auto& r = records[id - first];
        if (atomicAdd(&r.visits, 1) == 0) {
            r.steps = steps;
            r.stopped = stopped;
            r.sum = s.sum;
        }
        return s.id == id ? 1.e9 + id % 7 + steps + stopped : -1.e12;
    }
};

void test_paths(int n, int horizon, unsigned first, bool bridge = false) {
    gpu::Engine engine(n, horizon, seed);
    Buffer<Record> records(n), split(n);
    Buffer<gpu::Moments> out(2);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMemsetAsync(records.data, 0, n * sizeof(Record), stream));
    check(cudaMemsetAsync(split.data, 0, n * sizeof(Record), stream));
    auto run = [&](gpu::PathRange range, Walk process, gpu::Moments* result) {
        if (bridge) engine.launch_bridge(range, process, result, stream);
        else engine.launch(range, process, result, stream);
    };
    run({first, n}, Walk{first, records.data}, out.data);
    // Split out of order so the same IDs occupy different lanes and refill rounds.
    const int cut = n / 3;
    const Walk walk{first, split.data};
    run({first + cut, n - cut}, walk, out.data + 1);
    if (cut) run({first, cut}, walk, out.data + 1);
    check(cudaStreamSynchronize(stream));
    check(cudaStreamDestroy(stream));

    const auto table = gpu::detail::prepare(horizon, seed);
    double sum = 0, squares = 0;
    for (int i = 0; i < n; ++i) {
        const unsigned id = first + i;
        const unsigned stop = lifetime(id);
        const unsigned steps = std::min(stop, unsigned(horizon));
        REQUIRE(records[i].visits == 1 && split[i].visits == 1);
        REQUIRE(records[i].steps == steps && records[i].stopped == (steps == stop));
        REQUIRE(records[i].sum == split[i].sum && std::isfinite(records[i].sum));
        if (i < 256) {
            double walk_sum = 0;
            auto normal = [&](unsigned j) {
                const auto w = reference(table[j / 2], id);
                const double r = std::sqrt(-2 * std::log(((w.x >> 9) + 0.5) * 0x1p-23));
                const double a = 6.283185307179586 * ((w.y >> 9) + 0.5) * 0x1p-23;
                return r * (j % 2 ? std::sin(a) : std::cos(a));
            };
            // Conditional levels computed in double, independently of the
            // GPU's running residual. Check stopped prefixes as well as X_T.
            if (bridge) {
                const double endpoint = std::sqrt(double(horizon)) * normal(0);
                for (unsigned j = 1; j <= steps; ++j) {
                    if (j == unsigned(horizon)) walk_sum = endpoint;
                    else {
                        const double m = horizon - j + 1;
                        walk_sum += (endpoint - walk_sum) / m + std::sqrt(1 - 1 / m) * normal(j);
                    }
                }
            } else {
                for (unsigned j = 0; j < steps; ++j) walk_sum += normal(j);
            }
            REQUIRE(std::abs(records[i].sum - walk_sum) < 3.e-6 * steps);
        }
        const double x = id % 7 + steps + (steps == stop);
        sum += x;
        squares += x * x;
    }
    REQUIRE(out[0].count == unsigned(n));
    REQUIRE(std::abs(out[0].mean - (1.e9 + sum / n)) < 1.e-6);
    REQUIRE(std::abs(out[0].m2 - (squares - sum * sum / n)) < 1.e-5 * n);
    const gpu::PathRange invalid[] = {{0, 0}, {0, n + 1}, {~0u, 2}};
    for (auto range : invalid) {
        try {
            engine.launch(range, walk, out.data, nullptr);
            REQUIRE(false);
        } catch (const std::invalid_argument&) {}
    }
}

struct Multiple {
    __device__ unsigned start(unsigned id) const { return id; }
    __device__ bool step(unsigned& id, unsigned age, float) const {
        return age + 1 == lifetime(id);
    }
    __device__ cuda::std::array<double, 3> finish(unsigned id, unsigned state, unsigned age,
                                                   bool stopped) const {
        return {1.e9 + id % 7, double(age), double(stopped && id == state)};
    }
};

void test_batch() {
    constexpr int horizon = 65;
    gpu::Engine engine(32769, horizon, seed, 3);
    Buffer<gpu::Moments> out(3);
    for (int n : {1, 31, 32, 33, 127, 128, 129, 159, 32769}) {
        const unsigned first = ~0u - (n - 1);
        engine.launch_batch<3>({first, n}, Multiple{}, out.data, nullptr);
        check(cudaDeviceSynchronize());
        double sums[3]{}, squares[3]{};
        for (int i = 0; i < n; ++i) {
            const unsigned id = first + i, stop = lifetime(id);
            const double x[] = {double(id % 7), double(std::min(stop, unsigned(horizon))),
                                double(stop <= horizon)};
            for (int k = 0; k < 3; ++k) {
                sums[k] += x[k];
                squares[k] += x[k] * x[k];
            }
        }
        for (int k = 0; k < 3; ++k) {
            const double mean = (k == 0 ? 1.e9 : 0) + sums[k] / n;
            REQUIRE(out[k].count == unsigned(n));
            REQUIRE(std::abs(out[k].mean - mean) < 1.e-6);
            REQUIRE(std::abs(out[k].m2 - (squares[k] - sums[k] * sums[k] / n)) < 1.e-6 * n);
        }
    }
    engine.launch_bridge<3>({0, 329}, Multiple{}, out.data, nullptr);
    check(cudaDeviceSynchronize());
    for (int k = 0; k < 3; ++k) REQUIRE(out[k].count == 329);
    gpu::Engine scalar(1, 1, seed);
    try {
        scalar.launch_batch<3>({0, 1}, Multiple{}, out.data, nullptr);
        REQUIRE(false);
    } catch (const std::invalid_argument&) {}
}

struct Paired {
    __device__ float start(unsigned) const { return 0; }
    __device__ bool step(float& x, unsigned, float z) const { return (x += z) < -3; }
    __device__ cuda::std::array<double, 2> finish(unsigned, float x, unsigned age, bool) const {
        return {x, double(age)};
    }
};

struct Scalar : Paired {
    __device__ float finish(unsigned, float x, unsigned, bool) const { return x; }
};

// Capture the first high-ID launch before the ordinary stream has a high
// table. Neither capture nor replay may change which table later calls use.
void test_captured_upgrade() {
    constexpr gpu::PathRange high{65535, 129};
    gpu::Engine engine(65536, 17, seed), reference(65537, 17, seed);
    Buffer<gpu::Moments> out(3);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    reference.launch(high, Scalar{}, out.data, stream);
    check(cudaStreamSynchronize(stream));
    cudaGraph_t graph;
    check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeGlobal));
    engine.launch(high, Scalar{}, out.data + 1, stream);
    check(cudaStreamEndCapture(stream, &graph));
    cudaGraphExec_t exec;
    check(cudaGraphInstantiate(&exec, graph, 0));
    engine.launch(high, Scalar{}, out.data + 2, stream);
    for (int i = 0; i < 2; ++i) {
        check(cudaMemsetAsync(out.data + 1, 0, sizeof(gpu::Moments), stream));
        check(cudaGraphLaunch(exec, stream));
        check(cudaStreamSynchronize(stream));
        for (int j : {1, 2}) {
            REQUIRE(out[j].count == high.count);
            REQUIRE(out[j].mean == out[0].mean && out[j].m2 == out[0].m2);
        }
    }
    check(cudaGraphExecDestroy(exec));
    check(cudaGraphDestroy(graph));
    check(cudaStreamDestroy(stream));
}

void test_replicas() {
    const std::vector<std::uint64_t> seeds{seed, 0, ~0ULL, seed};
    constexpr unsigned width = 2;
    Buffer<gpu::Moments> grouped(width * seeds.size()), one(width);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    // Short scalar launches write fewer partials per seed than refill.
    // Exercise a partially occupied last block and padded lookup tables.
    {
        constexpr int paths = 131072 + 512;
        auto batch = gpu::Engine::replicated(paths, 9, seeds);
        batch.launch({7, paths}, Scalar{}, grouped.data, stream);
        check(cudaStreamSynchronize(stream));
        for (unsigned r = 0; r < seeds.size(); ++r) {
            gpu::Engine single(paths, 9, seeds[r]);
            single.launch({7, paths}, Scalar{}, one.data, stream);
            check(cudaStreamSynchronize(stream));
            REQUIRE(grouped[r].count == paths);
            REQUIRE(std::abs(grouped[r].mean - one[0].mean) < 1.e-10);
            REQUIRE(std::abs(grouped[r].m2 - one[0].m2) < 1.e-10 * one[0].m2);
        }
    }
    // An odd number of pairs forces padding between seed tables.
    auto engine = gpu::Engine::replicated(32769, 65, seeds, width);
    for (int n : {31, 128, 129, 4096, 32769}) {
        const gpu::PathRange range{~0u - unsigned(n - 1), n};
        for (bool bridge : {false, true}) {
            auto run = [&](gpu::Engine& e, gpu::Moments* out) {
                if (bridge) e.launch_bridge<width>(range, Paired{}, out, stream);
                else e.launch_batch<width>(range, Paired{}, out, stream);
            };
            run(engine, grouped.data);
            check(cudaStreamSynchronize(stream));
            for (unsigned r = 0; r < seeds.size(); ++r) {
                gpu::Engine single(n, 65, seeds[r], width);
                run(single, one.data);
                check(cudaStreamSynchronize(stream));
                for (unsigned k = 0; k < width; ++k) {
                    const auto a = grouped[r * width + k], b = one[k];
                    REQUIRE(a.count == unsigned(n) && a.count == b.count);
                    REQUIRE(std::abs(a.mean - b.mean) < 1.e-10);
                    REQUIRE(std::abs(a.m2 - b.m2) <= 1.e-10 * std::max(1., b.m2));
                }
            }
            REQUIRE(grouped[0].mean != grouped[width].mean);
        }
    }
    // A larger capacity prepares both planes together for every seed. Compare
    // it with the upgraded short engine across the 24-bit boundary.
    auto eager = gpu::Engine::replicated(65537, 65, seeds, width);
    Buffer<gpu::Moments> full(width * seeds.size());
    const gpu::PathRange boundary{(1u << 24) - 64, 129};
    engine.launch_batch<width>(boundary, Paired{}, grouped.data, stream);
    eager.launch_batch<width>(boundary, Paired{}, full.data, stream);
    check(cudaStreamSynchronize(stream));
    for (unsigned j = 0; j < width * seeds.size(); ++j) {
        REQUIRE(full[j].count == boundary.count && grouped[j].count == boundary.count);
        REQUIRE(full[j].mean == grouped[j].mean && full[j].m2 == grouped[j].m2);
    }
    // Refresh both an upgraded and a contiguous table, then check a fresh reference.
    const std::vector<std::uint64_t> next{1, 2, 3, 4};
    auto narrow = gpu::Engine::replicated(32769, 65, seeds, width);
    auto fresh = gpu::Engine::replicated(32769, 65, next, width);
    for (auto* target : {&engine, &eager, &narrow}) {
        target->reseed(next, stream);
        target->launch_batch<width>(boundary, Paired{}, grouped.data, stream);
        fresh.launch_batch<width>(boundary, Paired{}, full.data, stream);
        check(cudaStreamSynchronize(stream));
        for (unsigned j = 0; j < width * seeds.size(); ++j) {
            REQUIRE(grouped[j].count == boundary.count);
            REQUIRE(full[j].mean == grouped[j].mean && full[j].m2 == grouped[j].m2);
        }
    }
    try {
        engine.reseed({1}, stream);
        REQUIRE(false);
    } catch (const std::invalid_argument&) {}
    engine.reseed(seeds, stream);
    // Reuse a portfolio workspace for one result per seed on the scalar path.
    engine.launch({0, 32769}, Scalar{}, grouped.data, stream);
    check(cudaStreamSynchronize(stream));
    for (unsigned r = 0; r < seeds.size(); ++r) {
        gpu::Engine single(32769, 65, seeds[r]);
        single.launch({0, 32769}, Scalar{}, one.data, stream);
        check(cudaStreamSynchronize(stream));
        REQUIRE(grouped[r].count == 32769);
        REQUIRE(std::abs(grouped[r].mean - one[0].mean) < 1.e-10);
        REQUIRE(std::abs(grouped[r].m2 - one[0].m2) < 1.e-10 * one[0].m2);
    }
    check(cudaStreamDestroy(stream));
    try {
        gpu::Engine::replicated(1, 1, {});
        REQUIRE(false);
    } catch (const std::invalid_argument&) {}
    try {
        gpu::Engine::replicated(std::numeric_limits<int>::max(), 1, seeds, 32);
        REQUIRE(false);
    } catch (const std::invalid_argument&) {}
}

int main() {
    test_replicas();
    test_captured_upgrade();
    test_samples();
    test_batch();
    for (int steps : {1, 2, 17, 65, 252, 1000})
        test_paths(24576, steps, (1u << 24) - 16384, true);
    test_paths(257, 65, 65536 - 127);
    test_paths(257, 65, 65536, true);
    test_paths(24576, 65, 0);
    test_paths(24576, 252, 0);
    test_paths(16385, 129, 0);
    test_paths(65536, 63, 0);
    test_paths(65536, 64, 0);
    test_paths(65536, 257, 0);
    for (int n : {32767, 32768, 32769, 65535, 65536, 65537}) test_paths(n, 252, (1u << 24) - 1234);
    for (int n : {1, 31, 32, 33, 127, 128, 129, 4099, 100003})
        test_paths(n, 65, ~0u - unsigned(n - 1));
    for (int steps : {1, 2, 3, 4, 7, 8, 9, 15, 17, 31, 32, 33, 252, 999})
        test_paths(515, steps, (1u << 24) - 300);
    // Full short-path warps, idle warps in the last block and fallback tails.
    test_paths(131072, 1, 0);
    test_paths(131072 + 512, 32, ~0u - (131072 + 511), true);
    test_paths(131073, 8, 0);
    test_paths(131072, 33, 0);
    test_paths(131073, 252, 0);
    test_paths(2051, 1, 0);
    test_paths(2051, 16, 0);
    test_paths(2051, 1000, 0);
}
