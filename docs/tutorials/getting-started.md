# Run a stopped walk

Start at zero and add one standard normal increment per step. Stop when
the position falls below −4 or after 252 steps. We will average the final
positions of 524,288 walks, including those that stopped early.

## Prepare a Linux machine

This walkthrough uses Ubuntu 24.04, GCC 13 and CUDA 12.8. Start with an
NVIDIA GPU and a working driver. Run `nvidia-smi` to check that the card
is visible. Under WSL, use the driver on the Windows host.

```sh
sudo apt-get update
sudo apt-get install -y git cmake build-essential
```

Install the [CUDA 12.8 toolkit](https://developer.nvidia.com/cuda-12-8-0-download-archive)
with NVCC, the runtime headers, CUB and Thrust. Check that the compiler
is available in the shell you will use for CMake.

```sh
export PATH="/usr/local/cuda-12.8/bin:$PATH"
nvcc --version
git clone https://github.com/bsandham/cuda_mc.git
cd cuda_mc
cmake -S . -B build -DCMAKE_BUILD_TYPE=Release
cmake --build build --target example_walk -j 3
./build/example_walk
```

CMake detects your GPU architecture and downloads the pinned Sobol
headers. The first build needs network access. A run on an RTX 4070 SUPER
printed the following line.

```text
paths=524288 mean=0.000469 m2=50771485.999309
```

Check that the count is exact. Floating-point results can vary across
builds. The mean is near zero even with a lower barrier because the
paths that survive can end far above zero.

## Follow one path

Here is the [source built by CMake](https://github.com/bsandham/cuda_mc/blob/main/examples/walk.cu).
`start` sets the initial position. A true return from `step` ends the path
and `finish` supplies its contribution to the mean. The host waits for
the stream before reading the managed result.

```cpp
--8<-- "examples/walk.cu"
```

## Measure how often the walk stops

In `examples/walk.cu`, replace the entire `finish` callback with this one.

```cpp
__device__ float finish(unsigned, float, unsigned, bool stopped) const {
    return stopped ? 1.f : 0.f;
}
```

Rebuild with `cmake --build build --target example_walk` and run
`./build/example_walk` again. The count stays the same. The mean now gives
the fraction that crossed the barrier. On the same GPU the output was
`paths=524288 mean=0.773012 m2=91993.858274`, so about 77.3% of walks stopped.

Next, [compute both statistics on the same paths](../how-to/launch.md).
