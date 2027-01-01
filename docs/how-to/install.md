# Install with CMake

From a [configured checkout](../tutorials/getting-started.md), build the
library and install it under an isolated prefix.

```sh
cmake --build build --target cuda_mc
cmake --install build --prefix "$PWD/build/prefix"
```

The install contains CUDA headers, a static library for CPU table preparation
and the `cuda_mc::cuda_mc` target. CMake fetches the checksum-verified
[Sobol header package](https://github.com/bsandham/sobol/releases/tag/v0.5.0)
when building the library. The C++23 translation unit calls Sobol 0.5.0's
batch export (`sobol::detail::packed_lms`, via `<sobol/path_batch.hpp>`) and
NVCC sees only the C++17-compatible `PathBasis` record. The install includes
that header and its licence. Consumers need no separate Sobol installation.
If the library was built with OpenMP, batch table preparation is parallel
and `find_package(cuda_mc)` requires OpenMP in turn; a build without OpenMP
prepares tables serially and imposes no such requirement on consumers.

## Test the installed package

Make sure NVCC is on your path. This smoke test targets SM 80 so it also
works on a machine with a toolkit and no GPU.

```sh
cmake -S tests/consumer -B build/consumer -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DCMAKE_PREFIX_PATH="$PWD/build/prefix"
cmake --build build/consumer
./build/consumer/check_install
```

The executable instantiates the kernel and checks invalid horizons before
any device allocation. A successful run exits with status zero and no output.

## Link your own executable

Save this as `CMakeLists.txt` next to a copy of
[walk.cu](https://github.com/bsandham/cuda_mc/blob/main/examples/walk.cu).

```cmake
cmake_minimum_required(VERSION 3.25)
project(walk LANGUAGES CXX CUDA)
find_package(cuda_mc CONFIG REQUIRED)
add_executable(walk walk.cu)
target_link_libraries(walk PRIVATE cuda_mc::cuda_mc)
```

From that directory, replace `/path/to/cuda_mc/build/prefix` with the
absolute install prefix. Use a machine with a visible GPU for this example.

```sh
cmake -S . -B build -DCMAKE_PREFIX_PATH=/path/to/cuda_mc/build/prefix \
  -DCMAKE_CUDA_ARCHITECTURES=native
cmake --build build
./build/walk
```
