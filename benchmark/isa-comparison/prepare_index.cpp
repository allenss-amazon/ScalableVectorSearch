/*
 * Copyright 2026 Intel Corporation
 *
 * Licensed under the Apache License, Version 2.0 (the "License");
 * you may not use this file except in compliance with the License.
 * You may obtain a copy of the License at
 *
 *     http://www.apache.org/licenses/LICENSE-2.0
 *
 * Unless required by applicable law or agreed to in writing, software
 * distributed under the License is distributed on an "AS IS" BASIS,
 * WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
 * See the License for the specific language governing permissions and
 * limitations under the License.
 */

// Builds the Vamana index the search benchmark loads.
//
// Built once and reused, including across machines: the construction itself is parallel and
// its graph depends on thread interleaving, so building per machine would compare two
// different graphs rather than two sets of distance kernels. The serialized format is
// portable, so copy the output directory rather than rebuilding it.

#include "svs/orchestrators/vamana.h"

#include <cstdio>
#include <string>

int main(int argc, char** argv) {
    if (argc != 4) {
        fmt::print(
            "Usage: {} <base.fvecs> <out_dir> <threads>\n"
            "\n"
            "Writes <out_dir>/{{config,graph,data}}, which search_bench loads.\n",
            argv[0]
        );
        return 1;
    }
    const std::string base = argv[1];
    const std::string out = argv[2];
    const size_t num_threads = std::stoul(argv[3]);

    // Conventional parameters for a million-scale float32 dataset; they reach recall@10 of
    // 0.998 on SIFT1M at a search window of 200. Changing them changes the graph, so every
    // scenario being compared has to use the same index, not merely the same parameters.
    auto parameters = svs::index::vamana::VamanaBuildParameters{
        1.2,  // alpha
        32,   // graph max degree
        200,  // search window size during construction
        750,  // max candidate pool size
        28,   // prune to degree
        true, // full search history
    };

    auto index = svs::Vamana::build<float>(
        parameters, svs::VectorDataLoader<float, 128>(base), svs::DistanceL2(), num_threads
    );
    index.save(out + "/config", out + "/graph", out + "/data");
    fmt::print("saved index to {}\n", out);
    return 0;
}
