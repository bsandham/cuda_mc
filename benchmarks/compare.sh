#!/usr/bin/env bash
# Run from the repository root. Build the same benchmark drivers against
# the published scalar API and the working tree, without changing checkouts.
set -euo pipefail
base=547b57e6495fc3c42bb555cd55a773a9e32d8189
work=$(mktemp -d "$PWD/build-compare.XXXXXX")
echo "Writing builds and measurements to $work"
mkdir "$work/source"
git archive "$base" | tar -x -C "$work/source"
cp benchmarks/{sampling,portfolio}.cu "$work/source/benchmarks/"
cat >> "$work/source/CMakeLists.txt" <<'CMAKE'

add_executable(benchmark_portfolio benchmarks/portfolio.cu)
target_link_libraries(benchmark_portfolio PRIVATE cuda_mc)
target_compile_definitions(benchmark_sampling PRIVATE SCALAR_ONLY)
target_compile_definitions(benchmark_portfolio PRIVATE SCALAR_ONLY)
CMAKE
cmake -S . -B "$work/after" -DCMAKE_BUILD_TYPE=Release "$@"
cmake -S "$work/source" -B "$work/before" -DCMAKE_BUILD_TYPE=Release "$@"
for version in before after; do
    cmake --build "$work/$version" --parallel 3
    ctest --test-dir "$work/$version" --output-on-failure
done
"$work/after/benchmark_sampling" --pilot > "$work/pilot.txt"
for i in 1 2 3 4 5; do
    versions=(before after)
    if (( i % 2 == 0 )); then versions=(after before); fi
    for version in "${versions[@]}"; do
        echo "run $i $version"
        "$work/$version/benchmark_sampling"
        "$work/$version/benchmark_sampling" --validation
        "$work/$version/benchmark_portfolio"
    done
done | tee "$work/results.txt"
