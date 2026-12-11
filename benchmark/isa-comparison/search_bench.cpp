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

// Vamana search throughput at one ISA level.
//
// The index is loaded, never built, so that every run walks the identical graph and the
// only difference between them is which distance kernel the dispatch chain selects. Build
// it once with prepare_index and reuse it, including across machines -- the serialized
// format is portable, and sharing one index is what makes a cross-machine comparison a
// comparison of kernels rather than of two different graphs.

#include "isa_levels.h"
#include "stats.h"

#include "svs/core/recall.h"
#include "svs/orchestrators/vamana.h"

#include <chrono>
#include <cstdio>
#include <string>
#include <vector>

namespace {

// Recall is reported per window so a run that silently degrades accuracy cannot pass as a
// speedup. Every ISA level must produce the same value here.
constexpr size_t num_neighbors = 10;

} // namespace

int main(int argc, char** argv) {
    if (argc != 7) {
        fmt::print(
            "Usage: {} <index_dir> <queries> <groundtruth> <isa_level> <threads> "
            "<repeats>\n"
            "\n"
            "  index_dir    directory written by prepare_index\n"
            "  queries      .fvecs query file\n"
            "  groundtruth  .ivecs groundtruth file\n"
            "  isa_level    none, avx2, avx512, avx512vnni, neon, neon_dotprod, neon_fhm\n"
            "  threads      search threads\n"
            "  repeats      timed passes over the query set; each is timed separately\n",
            argv[0]
        );
        return 1;
    }
    const std::string index_dir = argv[1];
    const std::string query_file = argv[2];
    const std::string groundtruth_file = argv[3];
    const std::string level = argv[4];
    const size_t num_threads = std::stoul(argv[5]);
    const size_t repeats = std::stoul(argv[6]);

    // The extent the kernels are specialized for. Must match the data's dimensionality and
    // be one of `svs::distance::supported_dim_list`, or the search runs the dynamic-extent
    // kernels instead and the comparison measures something else.
    constexpr size_t dims = 128;

    auto queries = svs::load_data<float>(query_file);
    auto groundtruth = svs::load_data<uint32_t>(groundtruth_file);
    if (queries.dimensions() != dims) {
        fmt::print(
            stderr,
            "This benchmark is compiled for {}-dimensional data; {} holds {}. Change "
            "`dims` "
            "to a value in svs::distance::supported_dim_list and rebuild.\n",
            dims,
            query_file,
            queries.dimensions()
        );
        return 1;
    }

    auto index = svs::Vamana::assemble<float>(
        index_dir + "/config",
        svs::GraphLoader(index_dir + "/graph"),
        svs::VectorDataLoader<float, dims>(index_dir + "/data"),
        svs::DistanceL2(),
        num_threads
    );

    // After the index is loaded, so that loading itself runs at whatever the host supports.
    isa::select(level);

    fmt::print(
        "# isa={} threads={} queries={} dims={} repeats={}\n",
        level,
        num_threads,
        queries.size(),
        queries.dimensions(),
        repeats
    );
    fmt::print(
        "window_size,recall_at_{},qps,qps_min,qps_max,qps_stddev,relative_spread,"
        "latency_ms_per_query\n",
        num_neighbors
    );

    for (size_t window : {10, 20, 30, 50, 75, 100, 150, 200}) {
        index.set_search_window_size(window);

        // One untimed pass, so the graph and the vectors it touches are resident for every
        // run rather than only for the later ones.
        auto results = index.search(queries, num_neighbors);
        double recall =
            svs::k_recall_at_n(groundtruth, results, num_neighbors, num_neighbors);

        auto rates = std::vector<double>{};
        rates.reserve(repeats);
        for (size_t i = 0; i < repeats; ++i) {
            auto start = std::chrono::steady_clock::now();
            results = index.search(queries, num_neighbors);
            auto elapsed =
                std::chrono::duration<double>(std::chrono::steady_clock::now() - start)
                    .count();
            rates.push_back(static_cast<double>(queries.size()) / elapsed);
        }
        auto qps = isa::summarize(std::move(rates));

        fmt::print(
            "{},{:.5f},{:.1f},{:.1f},{:.1f},{:.1f},{:.4f},{:.5f}\n",
            window,
            recall,
            qps.median,
            qps.min,
            qps.max,
            qps.stddev,
            qps.relative_spread(),
            qps.median > 0 ? 1e3 / qps.median : 0
        );
        std::fflush(stdout);
    }
    return 0;
}
