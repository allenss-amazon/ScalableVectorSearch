#!/usr/bin/env bash
# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

# Compiles the probes. They have no SVS dependency, so unlike the benchmarks in the parent
# directory this needs no build tree.
#
# Each probe builds on every host: the ones that do not apply to the host's architecture
# compile to a program that says so. They are built at the baseline architecture on purpose,
# so that what a probe reports is what the shipped baseline kernels would do; a probe that
# needs a feature beyond the baseline enables it for the one function that uses it and
# checks for it at run time.
#
# Usage: build.sh [out_dir]
#

set -euo pipefail

OUT=${1:-.}
HERE=$(cd "$(dirname "$0")" && pwd)
mkdir -p "$OUT"

case "$(uname -m)" in
    aarch64) BASELINE=(-march=armv8-a) ;;
    x86_64) BASELINE=(-march=x86-64 -mtune=generic) ;;
    *) BASELINE=() ;;
esac

for prog in clock arm_kernel_shape x86_vector_width; do
    g++ -O3 -std=c++20 -Wall -Wextra -Wpedantic "${BASELINE[@]}" \
        -o "$OUT/$prog" "$HERE/$prog.cpp"
    echo "built $OUT/$prog"
done

cat <<'NOTE'

Run each on an otherwise idle machine, pinned to one core:

  taskset -c 8 ./clock              # effective frequency; run again on several cores
  taskset -c 8 ./arm_kernel_shape   # accumulator chains, reduction cost, FMLAL
  taskset -c 8 ./x86_vector_width   # 128-bit against 256-bit, same kernel

arm_kernel_shape reports the SVE vector length only when built with SVE:

  g++ -O3 -std=c++20 -march=armv8.2-a+sve -o arm_kernel_shape_sve arm_kernel_shape.cpp
NOTE
