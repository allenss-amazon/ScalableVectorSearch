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

# Compiles these programs against an existing SVS build tree.
#
# Deliberately not a CMake target of the main build: the point of this directory is to
# compare two SVS trees -- a modified one against a pristine one -- from one set of sources,
# so the tree to build against is an argument rather than the enclosing project.
#
# Usage: build.sh <svs_source_root> <svs_build_dir> <out_dir>
#
# <svs_build_dir> must be a configured and built SVS tree, since this links its per-ISA
# object archive and its fetched fmt and spdlog.

set -euo pipefail

if [[ $# -ne 3 ]]; then
    sed -n '/^# Usage:/,/^#$/p' "$0" >&2
    exit 1
fi

SRC=$1
BUILD=$2
OUT=$3
HERE=$(cd "$(dirname "$0")" && pwd)

for required in "$SRC/include/svs/core/distance/euclidean.h" \
                "$BUILD/_deps/fmt-build/libfmt.a" \
                "$BUILD/_deps/spdlog-build/libspdlog.a"; do
    if [[ ! -e $required ]]; then
        echo "build.sh: $required is missing; is $BUILD a configured and built SVS tree?" >&2
        exit 1
    fi
done

mkdir -p "$OUT"

INC=(-I "$HERE"
     -I "$SRC/include"
     -I "$BUILD/_deps/eve-src/include"
     -I "$BUILD/_deps/robinmap-src/include"
     -I "$BUILD/_deps/fmt-src/include"
     -I "$BUILD/_deps/spdlog-src/include"
     -isystem "$BUILD/_deps/tomlplusplus-src/include")

# The generated dispatch-surface header, and only where the tree generates one: a tree with
# no surface for its target -- upstream SVS on AArch64 -- has no such directory, and that is
# a tree this script must still build, being the "before" side of the comparison. It must
# come first so the generated header wins over the committed copy.
if [[ -d "$BUILD/generated/include" ]]; then
    INC=(-I "$BUILD/generated/include" "${INC[@]}")
fi

# These mirror the defaults the main build compiles the library with. They are spelled out
# rather than read from the build tree because the programs are compiled outside CMake, and
# a mismatch in SVS_CHECK_BOUNDS in particular would change what is being measured.
DEFS=(-DSVS_CHECK_BOUNDS=0
      -DSVS_ENABLE_NUMA=0
      -DSVS_INITIALIZE_LOGGER=1
      -DSVS_ENABLE_IVF=0
      -DSVS_VERSION_MAJOR=0
      -DSVS_VERSION_MINOR=5
      -DSVS_VERSION_PATCH=0
      -DSPDLOG_COMPILED_LIB
      -DSPDLOG_FMT_EXTERNAL)

# The per-ISA-level object archive, whichever target this tree produced. A tree with no
# dispatch surface for its target -- upstream SVS on AArch64 -- produces none, and the
# kernels are then instantiated into these programs instead, which is exactly the
# configuration being measured.
LIBS=()
for candidate in "$BUILD/libsvs_arm_objects.a" "$BUILD/libsvs_x86_objects.a"; do
    [[ -f $candidate ]] && LIBS+=("$candidate")
done
LIBS+=("$BUILD/_deps/fmt-build/libfmt.a"
       "$BUILD/_deps/spdlog-build/libspdlog.a"
       -fopenmp
       -lpthread)

for prog in search_bench kernel_bench prepare_index bitcheck; do
    g++ -O3 -std=c++20 -fopenmp -DSVS_ENABLE_OMP=1 \
        "${INC[@]}" "${DEFS[@]}" \
        -o "$OUT/$prog" "$HERE/$prog.cpp" "${LIBS[@]}"
    echo "built $OUT/$prog"
done
