#include <cuda_mc/engine.cuh>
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

__global__ void sample(const gpu::detail::Pair* table, uint2* words, float2* normals) {
    const unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    words[i] = gpu::detail::words(table[i % 500], i * 0x9e3779b9u);
    normals[i] = gpu::detail::normal_pair(words[i]);
}

void test_samples() {
    const auto host = gpu::detail::prepare(1000, seed);
    Buffer<gpu::detail::Pair> table(500);
    std::copy(host.begin(), host.end(), table.data);
    constexpr unsigned draws = 1 << 18;
    Buffer<uint2> words(draws);
    Buffer<float2> normals(draws);
    sample<<<draws / 128, 128>>>(table.data, words.data, normals.data);
    check(cudaDeviceSynchronize());
    for (unsigned i = 0; i < draws; ++i) {
        const unsigned id = i * 0x9e3779b9u;
        std::uint64_t expected = 0;
        for (unsigned b = 0; b < 4; ++b)
            expected ^= host[i % 500].words[b][(id >> (8 * b)) & 255];
        REQUIRE(words[i].x == unsigned(expected) && words[i].y == expected >> 32);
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

void test_paths(int n, int horizon, unsigned first) {
    gpu::Engine engine(n, horizon, seed);
    Buffer<Record> records(n), split(n);
    Buffer<gpu::Moments> out(2);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    check(cudaMemsetAsync(records.data, 0, n * sizeof(Record), stream));
    check(cudaMemsetAsync(split.data, 0, n * sizeof(Record), stream));
    engine.launch({first, n}, Walk{first, records.data}, out.data, stream);
    // Split out of order so the same IDs occupy different lanes and refill rounds.
    const int cut = n / 3;
    const Walk walk{first, split.data};
    engine.launch({first + cut, n - cut}, walk, out.data + 1, stream);
    if (cut) engine.launch({first, cut}, walk, out.data + 1, stream);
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
            for (unsigned j = 0; j < steps; j += 2) {
                const auto w = gpu::detail::words(table[j / 2], id);
                const double r = std::sqrt(-2 * std::log(((w.x >> 9) + 0.5) * 0x1p-23));
                const double a = 6.283185307179586 * ((w.y >> 9) + 0.5) * 0x1p-23;
                walk_sum += r * std::cos(a);
                if (j + 1 < steps) walk_sum += r * std::sin(a);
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

int main() {
    test_samples();
    for (int n : {1, 31, 32, 33, 127, 128, 129, 4099, 100003})
        test_paths(n, 65, ~0u - unsigned(n - 1));
    test_paths(2051, 1, 0);
    test_paths(2051, 16, 0);
    test_paths(2051, 1000, 0);
}
