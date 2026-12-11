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

# Runs the kernel and search benchmarks at each named ISA level, writing one CSV per cell
# into <out_dir>. summarize.py turns those CSVs into comparison tables.
#
# File names encode the cell: kernel_<tag>_<isa>.csv and
# search_<tag>_<isa>_<threads>t.csv. <tag> names the machine and build, so results from
# several hosts can be collected into one directory.
#
# Usage: run_matrix.sh <bin_dir> <corpus_dir> <out_dir> <tag> <isa_level>...
#
# Example, comparing a modified tree against a pristine one on the same host:
#   run_matrix.sh ./bin         ~/corpus results g4   none neon_dotprod neon_fhm
#   run_matrix.sh ./bin-upstream ~/corpus results g4up none

set -euo pipefail

if [[ $# -lt 5 ]]; then
    sed -n '/^# Usage:/,/^#$/p' "$0" >&2
    exit 1
fi

BIN=$1
CORPUS=$2
OUT=$3
TAG=$4
shift 4

# Thread counts. One thread is the topology-neutral comparison; 16 is small enough to fit
# one NUMA node on every machine this was run on, which keeps a multi-socket host from being
# compared against a single-node one across its interconnect. Override with THREADS="1 16 64".
read -r -a THREADS <<< "${THREADS:-1 16}"

# Timed passes per cell. Five is enough for a median and a spread -- the observed spread is
# well under 1% on an otherwise idle machine -- while keeping the slowest cell, a scalar
# baseline at one thread, to a few minutes. Raise it when a difference is close to the
# spread the output reports.
REPEATS=${REPEATS:-5}

mkdir -p "$OUT"

# The corpus layout fetch_corpus.sh produces, or a flat directory holding the same files.
QUERIES="$CORPUS/sift/sift_query.fvecs"
GROUNDTRUTH="$CORPUS/sift/sift_groundtruth.ivecs"
[[ -f $QUERIES ]] || QUERIES="$CORPUS/sift_query.fvecs"
[[ -f $GROUNDTRUTH ]] || GROUNDTRUTH="$CORPUS/sift_groundtruth.ivecs"
INDEX="$CORPUS/sift1m_index"

for required in "$QUERIES" "$GROUNDTRUTH" "$INDEX"; do
    if [[ ! -e $required ]]; then
        echo "run_matrix.sh: $required is missing." >&2
        echo "Run fetch_corpus.sh, then prepare_index, before this script." >&2
        exit 1
    fi
done

for isa in "$@"; do
    echo "== kernels: $TAG/$isa"
    "$BIN/kernel_bench" "$isa" > "$OUT/kernel_${TAG}_${isa}.csv"
    for threads in "${THREADS[@]}"; do
        echo "== search: $TAG/$isa/${threads}t"
        "$BIN/search_bench" "$INDEX" "$QUERIES" "$GROUNDTRUTH" \
            "$isa" "$threads" "$REPEATS" \
            > "$OUT/search_${TAG}_${isa}_${threads}t.csv"
    done
done
echo "done: $TAG -> $OUT"
