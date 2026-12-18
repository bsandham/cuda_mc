#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."

# Doxygen parses the CUDA header directly. Remove stale symbols before checking it.
rm -rf docs/api
doxygen Doxyfile
for type in PathRange Moments; do
    test -s "docs/api/structcuda__mc_1_1${type}.html"
done
for name in Engine replicated launch launch_batch launch_bridge; do
    grep -q ">$name</a>" docs/api/classcuda__mc_1_1Engine.html || {
        echo "Missing Engine member in generated API reference: $name" >&2
        exit 1
    }
done
properdocs build --clean --strict
