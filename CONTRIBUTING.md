# Contributing to cuda_mc

[Open an issue](https://github.com/bsandham/cuda_mc/issues) for a question,
a reproducible bug or a design discussion. For a first change, try running
the walk tutorial, improving a confusing step or adding a boundary case to
the existing tests. You can send small fixes directly as pull requests.

Run the commands below from the repository root. Choose the checks that
cover your change and say which ones you ran.

## Documentation only

You need Python 3.12 and Doxygen. No CUDA toolkit or GPU is needed.
On Ubuntu 24.04, install `python3-venv` and `doxygen` first.

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements-docs.txt
scripts/build-docs.sh
properdocs serve
```

Open [the local preview](http://127.0.0.1:8000/cuda_mc/). The script
regenerates the public API from `include/cuda_mc/engine.cuh` and builds
the searchable site with warnings treated as errors. Rerun it after
changing header comments. Edit this guide in the root `CONTRIBUTING.md`
and the walk in `examples/walk.cu`. The site includes both directly.
Add new pages to `properdocs.yml`. Leave `docs/api/` and `site/` untracked.

## No CUDA toolkit

With a sibling Sobol checkout at `../sobol`, you can still check the
CPU table preparation. You need GCC 13 or 14: the Sobol headers use
C++23 and `<experimental/simd>`.

```sh
g++ -std=c++23 -O2 -I include -I ../sobol/src tests/sobol.cpp \
  src/prepare.cpp -o /tmp/test_cuda_mc_sobol && /tmp/test_cuda_mc_sobol
```

The sibling checkout supplies headers only. This route bypasses CMake
and FetchContent entirely, so it does not use the pinned Sobol 0.5.0
archive that CMake downloads. Without `-fopenmp`, batch preparation
runs serially, which is fine for this test. The check covers
`src/prepare.cpp` and table parity only: it compiles no kernels and
runs nothing on a GPU.

## Toolkit available, no GPU

Use CMake 3.25+, GCC 13 or 14 with C++23 and `<experimental/simd>`,
and CUDA 12.8 with NVCC, CUB and Thrust. Put NVCC on your path.
CMake downloads the pinned Sobol dependency on first configuration.

```sh
cmake -S . -B build/host -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80
cmake --build build/host -j 3 --target test_sobol
ctest --test-dir build/host -R '^sobol$' --no-tests=error --output-on-failure
```

The CPU test checks the prepared tables against PathNet. Omit
`--target test_sobol` to compile the GPU tests, example and benchmarks
as well. Hosted [CUDA CI](https://github.com/bsandham/cuda_mc/actions/workflows/ci.yml)
also installs the package and builds a separate consumer. It cannot run
GPU kernels.

## Test a local Sobol package

Make changes to sequence generation, scrambling and packed export in the
[Sobol project](https://github.com/bsandham/sobol). The CUDA project owns
the choice of horizon and scramble, device lookup tables and normal transform.
To test changes across sibling checkouts, build a local installation of
the same Sobol version pinned in `CMakeLists.txt`.

```sh
cmake -S ../sobol -B build/sobol-package -DCMAKE_BUILD_TYPE=Release
cmake --install build/sobol-package --prefix "$PWD/build/sobol-prefix"
cmake -S . -B build/local -DCMAKE_BUILD_TYPE=Release -DCMAKE_CUDA_ARCHITECTURES=80 \
  -DFETCHCONTENT_SOURCE_DIR_SOBOL="$PWD/build/sobol-prefix"
cmake --build build/local --target test_sobol
ctest --test-dir build/local -R '^sobol$' --no-tests=error --output-on-failure
```

Point the override at the extracted or installed package root. Use a fresh
build directory without the override to verify the published archive.

## GPU available

Use a fresh build directory so CMake detects your GPU architecture.

```sh
cmake -S . -B build/gpu -DCMAKE_BUILD_TYPE=Release
cmake --build build/gpu -j 3
ctest --test-dir build/gpu --output-on-failure
./build/gpu/example_walk
```

## What to include in a pull request

| Change | Evidence to include |
|---|---|
| Sampling or preparation | Add a regression to `tests/sobol.cpp` or `tests/engine.cu`. Check ID boundaries and split ranges. Flag any change to seeded draws. |
| Scheduling, payoffs or reduction | Check stop flags, step counts, means and M2 in `tests/engine.cu`. Cover the affected tail, batch or seed layout. Explain tolerance changes. |
| Performance | Compare the same workload and seeds on both revisions. Report hardware, flags, repeated timings and spread. Separate GPU and wall time. Check accuracy when the estimator changes. |
| API or packaging | Update the header comments and guides. Run the [installed consumer](https://bsandham.github.io/cuda_mc/how-to/install/) in addition to the relevant tests. |
| Documentation | Run the strict build and check the rendered page. Try any changed commands and report steps you could not run. |

Keep the diff focused. Use four spaces and match nearby code. CUDA
translation units use C++17. The CPU preparation code uses C++23.
There is no enforced formatter.

Explain the problem, your change and how you checked it. If you lack a GPU,
say which checks still need a GPU run. For a bug, include a minimal process,
seed, path range, horizon, launch mode, environment and expected and actual
results.

If you used AI to write code or prose, disclose its role in the pull request.
Review every line, be able to explain the change yourself and run the
applicable checks. Report only measurements you actually collected.
