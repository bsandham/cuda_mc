#include <cuda_mc/fused.cuh>
#include <cuda_mc/normal.cuh>
#include <cuda_mc/philox.cuh>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>

namespace gpu = cuda_mc;

namespace {

#define REQUIRE(condition) do { if (!(condition)) { \
    std::fprintf(stderr, "line %d: %s\n", __LINE__, #condition); std::exit(1); \
} } while (false)

void check(cudaError_t status) {
    if (status != cudaSuccess) {
        std::fprintf(stderr, "%s\n", cudaGetErrorString(status));
        std::exit(1);
    }
}

template<class T>
struct Buffer {
    T* data;
    explicit Buffer(unsigned n) { check(cudaMallocManaged(&data, n * sizeof(T))); }
    ~Buffer() { check(cudaFree(data)); }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    T& operator[](unsigned i) { return data[i]; }
};

struct Process {
    unsigned mode;
    struct State { unsigned id, hash, stop; };

    __host__ __device__ State start(unsigned id) const {
        unsigned stop = 1 + ((id * 37) % 101);
        if (mode == 0) stop = 1;
        if (mode == 1) stop = 1000;
        if (mode == 3) stop = id < 16 ? 1 : 1000;
        return {id, id + 17, stop};
    }
    __host__ __device__ bool step(State& s, unsigned age) const {
        s.hash = s.hash * 1664525u + age;
        return age + 1 == s.stop;
    }
};

struct Record {
    unsigned visits, id, hash, steps, stopped;
};

struct Store {
    Record* result;
    __device__ void operator()(unsigned id, Process::State s, unsigned steps, bool stopped) const {
        auto& r = result[id];
        if (atomicAdd(&r.visits, 1) == 0) {
            r.id = s.id;
            r.hash = s.hash;
            r.steps = steps;
            r.stopped = stopped;
        }
    }
};

// Independently simulate only path lifetimes on the host, one transition at
// a time. Count issued rounds without using ballots or the GPU's chunk maxima.
template<class Schedule>
std::uint64_t reference_work(Process process, unsigned first, unsigned end, unsigned horizon) {
    unsigned left[32]{};
    unsigned next = first;
    auto fill = [&] {
        for (auto& remaining : left)
            if (!remaining && next < end)
                remaining = std::min(horizon, process.start(next++).stop);
    };
    fill();
    std::uint64_t rounds = 0;
    [[maybe_unused]] unsigned since_poll = 0;
    for (;;) {
        unsigned vacancies = 0;
        bool advanced = false;
        for (auto& remaining : left) {
            if (remaining) {
                --remaining;
                advanced = true;
            }
            vacancies += remaining == 0;
        }
        if (!advanced) break;
        ++rounds;
        if constexpr (Schedule::paths_per_warp > 32) {
            if (++since_poll == Schedule::interval || vacancies == 32) {
                if (vacancies >= Schedule::threshold) fill();
                since_poll = 0;
            }
        }
    }
    return rounds * 32;
}

template<class Schedule>
void test_paths(int paths, int horizon, unsigned mode, bool measure) {
    const unsigned warps = gpu::warp_count<Schedule>(paths);
    Buffer<Record> records(paths + 32);
    Buffer<std::uint64_t> slots(warps + 3);
    check(cudaMemset(records.data, 0, (paths + 32) * sizeof(Record)));
    check(cudaMemset(slots.data, 0, (warps + 3) * sizeof(std::uint64_t)));
    Process process{mode};
    check(gpu::launch<Schedule>(paths, horizon, process, Store{records.data},
                                nullptr, measure ? slots.data : nullptr));
    check(cudaDeviceSynchronize());

    for (int j = 0; j < 32; ++j) REQUIRE(records[paths + j].visits == 0);
    for (int j = 0; j < 3; ++j) REQUIRE(slots[warps + j] == 0);
    for (unsigned w = 0; w < warps; ++w) {
        unsigned first = w * Schedule::paths_per_warp;
        unsigned end = std::min(unsigned(paths), first + Schedule::paths_per_warp);
        unsigned live = 0;
        for (unsigned i = first; i < end; ++i) {
            auto s = process.start(i);
            const unsigned steps = std::min(s.stop, unsigned(horizon));
            for (unsigned j = 0; j < steps; ++j) process.step(s, j);
            auto r = records[i];
            REQUIRE(r.visits == 1 && r.id == i && r.hash == s.hash);
            REQUIRE(r.steps == steps && r.stopped == (steps == s.stop));
            live += steps;
        }
        if (!measure) continue;
        REQUIRE(slots[w] >= live && slots[w] % 32 == 0);
        // With mode 3, 16 paths stop immediately and the others run 9 steps.
        // Admit 16 at step 8 and the final 16 at step 16, then drain for 9.
        if (mode == 3) REQUIRE(slots[w] == 32 * (8 + 8 + 9));
        REQUIRE(slots[w] == reference_work<Schedule>(process, first, end, horizon));
    }
}

template<class Source>
struct Noise {
    std::uint64_t seed;
    struct State {
        gpu::NormalStream<Source> rng;
        float value;
        unsigned last;
    };

    __device__ State start(unsigned id) const {
        return {gpu::NormalStream<Source>::start(seed, id), 0, id % 19};
    }

    __device__ bool step(State& s, unsigned age) const {
        s.value += s.rng.next();
        return age == s.last;
    }
};

struct Save {
    float* samples;
    template<class State>
    __device__ void operator()(unsigned id, const State& s, unsigned, bool) const {
        samples[id] = s.value;
    }
};

template<class Source>
void test_streams() {
    constexpr int n = 8195;
    Buffer<float> reference(n), actual(n), split(n);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    for (std::uint64_t key : {0ULL, 42ULL, 0xffffffffffffffffULL}) {
        check(gpu::launch<gpu::Fixed>(n, 17, Noise<Source>{key}, Save{reference.data}, stream));
        check(gpu::launch<gpu::Refill<3, 3>>(n, 17, Noise<Source>{key}, Save{actual.data}, stream));
        // Deliberately split inside a Sobol group, switch schedule and launch
        // out of order. Both the sampler and the emitter need global IDs.
        check(cudaMemsetAsync(split.data, 0xff, n * sizeof(float), stream));
        check(gpu::launch<gpu::Refill<4, 8, 97>>({515, n - 515}, 17, Noise<Source>{key},
                                                 Save{split.data}, stream));
        check(gpu::launch<gpu::Fixed>({0, 515}, 17, Noise<Source>{key}, Save{split.data}, stream));
        check(cudaStreamSynchronize(stream));
        for (int i = 0; i < n; ++i) {
            REQUIRE(actual[i] == reference[i]);
            REQUIRE(split[i] == reference[i]);
        }
    }
    check(cudaStreamDestroy(stream));
}

// Check the first two dimensions using the direction-number recurrence
// independently of the five-bit GPU implementation.
constexpr std::uint64_t seed = 0x917354b601234567ULL;
constexpr unsigned draws = 1 << 20;

template<unsigned Width>
__global__ void sample(uint2* words, float2* normals) {
    unsigned i = blockIdx.x * blockDim.x + threadIdx.x;
    const unsigned pair = (i / Width) * 1031u;
    auto rng = gpu::Sobol<Width>::start(seed, i, pair);
    words[i] = rng.next();
    normals[i] = gpu::normal_pair(rng.words(pair));
}

template<unsigned Width>
void test_rng() {
    Buffer<uint2> words(draws);
    Buffer<float2> normals(draws);
    sample<Width><<<draws / 128, 128>>>(words.data, normals.data);
    check(cudaDeviceSynchronize());
    double sum = 0, squares = 0;
    for (unsigned i = 0; i < draws; ++i) {
        const std::uint64_t group = i / Width;
        auto z = (((group << 32) + group * 1031 + 1) * 0x9e3779b97f4a7c15ULL) ^ seed;
        z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ULL;
        z = (z ^ (z >> 27)) * 0x94d049bb133111ebULL;
        z ^= z >> 31;
        unsigned x = unsigned(z), y = unsigned(z >> 32);
        const unsigned lane = i % Width;
        unsigned g = lane ^ (lane >> 1);
        unsigned dx = 1u << 31, dy = dx;
        for (; g; g >>= 1) {
            if (g & 1) {
                x ^= dx;
                y ^= dy;
            }
            dx >>= 1;
            dy ^= dy >> 1;
        }
        REQUIRE(words[i].x == x && words[i].y == y);
        const double u = ((x >> 9) + 0.5) * 0x1p-23;
        const double v = ((y >> 9) + 0.5) * 0x1p-23;
        const double r = std::sqrt(-2 * std::log(u));
        const double theta = 6.283185307179586 * v;
        REQUIRE(std::abs(normals[i].x - r * std::cos(theta)) < 2.e-6);
        REQUIRE(std::abs(normals[i].y - r * std::sin(theta)) < 2.e-6);
        sum += normals[i].x;
        squares += double(normals[i].x) * normals[i].x;
    }
    REQUIRE(std::abs(sum / draws) < 0.02);
    REQUIRE(std::abs(squares / draws - 1) < 0.02);
}

__global__ void philox_check(uint2* data) {
    auto rng = gpu::Philox::start(0, 0);
    data[0] = rng.next();
    data[1] = rng.next();

    auto path = gpu::Philox::start(seed, 17);
    for (int i = 0; i < 23; ++i) path.next();
    data[2] = path.next();
    data[3] = gpu::Philox::start(seed, 17, 23).next();
    data[4] = gpu::Philox::start(seed, 18, 23).next();
}

void test_philox() {
    Buffer<uint2> data(5);
    philox_check<<<1, 1>>>(data.data);
    check(cudaDeviceSynchronize());
    // Philox4x32-10, zero counter and key.
    REQUIRE(data[0].x == 0x6627e8d5u && data[0].y == 0xe169c58du);
    REQUIRE(data[1].x == 0xbc57ac4cu && data[1].y == 0x9b00dbd8u);
    REQUIRE(data[2].x == data[3].x && data[2].y == data[3].y);
    REQUIRE(data[2].x != data[4].x || data[2].y != data[4].y);
}

// A large common offset exposes cancellation in a naive sum of squares.
struct Project {
    __device__ double operator()(unsigned id, const Process::State& state, unsigned steps,
                                 bool stopped) const {
        if (id != state.id) return -1e12;
        return 1e9 + (id % 7) + steps + (stopped ? 1 : 0);
    }
};

template<class Schedule>
void test_fused(int n) {
    const gpu::PathRange range{~0u - unsigned(n - 1), n};
    Buffer<gpu::Moments> result(1);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
    std::size_t bytes = 0;
    auto run = [&](void* scratch) {
        return gpu::launch_moments<Schedule>(range, 65, Process{2}, Project{},
                                             result.data, scratch, bytes, stream);
    };
    check(run(nullptr));
    REQUIRE(bytes > 0);
    void* scratch;
    check(cudaMalloc(&scratch, bytes));
    const auto required = bytes;
    --bytes;
    REQUIRE(run(scratch) == cudaErrorInvalidValue);
    REQUIRE(bytes == required);
    check(run(scratch));
    check(cudaStreamSynchronize(stream));

    double sum = 0, squares = 0;
    for (int i = 0; i < n; ++i) {
        unsigned id = range.first + i;
        const auto stop = Process{2}.start(id).stop;
        const double centred = id % 7 + std::min(stop, 65u) + (stop <= 65);
        sum += centred;
        squares += centred * centred;
    }
    REQUIRE(result[0].count == unsigned(n));
    REQUIRE(std::abs(result[0].mean - (1e9 + sum / n)) < 1e-6);
    REQUIRE(std::abs(result[0].m2 - (squares - sum * sum / n)) < 1e-5 * n);
    check(cudaFree(scratch));
    check(cudaStreamDestroy(stream));
}

void test_moments(int n) {
    Buffer<double> data(n);
    Buffer<gpu::Moments> result(1);
    // Work around the known offset so the host sums are exact integers.
    double sum = 0, squares = 0;
    for (int i = 0; i < n; ++i) {
        data[i] = 1.e9 + (i % 7);
        sum += i % 7;
        squares += (i % 7) * (i % 7);
    }
    const double mean = 1.e9 + sum / n;
    const double m2 = squares - sum * sum / n;
    std::size_t bytes = 0;
    check(gpu::reduce_moments(data.data, n, result.data, nullptr, bytes));
    void* scratch;
    check(cudaMalloc(&scratch, bytes));
    check(gpu::reduce_moments(data.data, n, result.data, scratch, bytes));
    check(cudaDeviceSynchronize());
    REQUIRE(result[0].count == unsigned(n));
    REQUIRE(std::abs(result[0].mean - mean) < 1.e-6);
    REQUIRE(std::abs(result[0].m2 - m2) < 1.e-6 * n);
    check(cudaFree(scratch));
}

} // namespace

int main() {
    REQUIRE(gpu::launch<gpu::Fixed>(0, 1, Process{}, Store{}) == cudaErrorInvalidValue);
    REQUIRE(gpu::launch<gpu::Refill<>>(32, -1, Process{}, Store{}) == cudaErrorInvalidValue);
    REQUIRE(gpu::launch<gpu::Fixed>({~0u, 2}, 1, Process{}, Store{}) == cudaErrorInvalidValue);
    std::size_t bytes = 0;
    REQUIRE(gpu::launch_moments<gpu::Fixed>({~0u, 2}, 1, Process{}, Project{}, nullptr,
                                             nullptr, bytes) == cudaErrorInvalidValue);
    for (int n : {1, 31, 32, 33, 127, 511, 512, 513, 4099}) {
        test_paths<gpu::Fixed>(n, 65, 2, true);
        test_paths<gpu::Refill<1, 1>>(n, 65, 2, true);
        test_paths<gpu::Refill<>>(n, 65, 2, true);
        test_paths<gpu::Refill<32, 3, 97>>(n, 65, 2, true);
        test_paths<gpu::Refill<7, 5, 101>>(n, 65, 2, true);
        test_paths<gpu::Refill<>>(n, 65, 2, false);
    }
    test_paths<gpu::Refill<>>(2051, 1, 0, true);
    test_paths<gpu::Refill<>>(2051, 17, 1, true);
    test_paths<gpu::Refill<>>(2051, 17, 0, true);
    test_paths<gpu::Refill<4, 8, 64>>(64, 9, 3, true);
    test_streams<gpu::Sobol<>>();
    test_streams<gpu::Sobol<32>>();
    test_streams<gpu::Philox>();
    test_rng<1>();
    test_rng<2>();
    test_rng<4>();
    test_rng<8>();
    test_rng<16>();
    test_rng<32>();
    test_philox();
    for (int n : {1, 31, 32, 33, 513, 100003}) {
        test_fused<gpu::Fixed>(n);
        test_fused<gpu::Refill<>>(n);
        test_fused<gpu::Refill<32, 3, 97>>(n);
    }
    test_moments(1);
    test_moments(100003);
    std::puts("CUDA engine invariants passed");
}
