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

# Downloads ANN_SIFT1M into <corpus_dir>.
#
# Provenance: the TEXMEX corpus from INRIA Rennes, the standard million-scale benchmark for
# this problem. 1,000,000 base vectors of 128 float32, 10,000 queries, and 100-nearest-
# neighbour groundtruth under squared Euclidean distance. 128 is in
# svs::distance::supported_dim_list, so the search runs the fixed-extent kernels.
#
# Not committed to the repository: it is 500 MB extracted.
#
# Usage: fetch_corpus.sh <corpus_dir>
#

set -euo pipefail

if [[ $# -ne 1 ]]; then
    sed -n '/^# Usage:/,/^#$/p' "$0" >&2
    exit 1
fi

CORPUS=$1
URL=ftp://ftp.irisa.fr/local/texmex/corpus/sift.tar.gz
# The archive is not published with a checksum, so this is the size the upstream server
# reports; it is a transfer check, not an integrity guarantee.
EXPECTED_BYTES=168280445

mkdir -p "$CORPUS"
cd "$CORPUS"

if [[ ! -f sift.tar.gz ]]; then
    echo "fetching $URL"
    curl -fSL -o sift.tar.gz.part "$URL"
    mv sift.tar.gz.part sift.tar.gz
fi

actual=$(stat -c %s sift.tar.gz)
if [[ $actual -ne $EXPECTED_BYTES ]]; then
    echo "fetch_corpus.sh: sift.tar.gz is $actual bytes, expected $EXPECTED_BYTES." >&2
    echo "Delete it and retry, or update EXPECTED_BYTES if upstream republished it." >&2
    exit 1
fi

tar xzf sift.tar.gz
echo "corpus ready in $CORPUS/sift:"
ls -l sift
