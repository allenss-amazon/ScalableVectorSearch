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

// Distance-kernel throughput for one ISA level, isolated from graph traversal.
//
// The index search benchmark measures the kernels as the search actually uses them, where
// a large share of the time is spent waiting for neighbor vectors. This one keeps the
// whole working set in cache, so what it reports is the arithmetic rate: the figure the
// NEON and Intel(R) AVX kernels differ on most.

#include "isa_levels.h"
#include "stats.h"
#include "svs/core/distance/cosine.h"
#include "svs/core/distance/euclidean.h"
#include "svs/core/distance/inner_product.h"

#include "svs/lib/avx_detection.h"
#include "svs/lib/float16.h"

#include "fmt/core.h"

#include <algorithm>
#include <chrono>
#include <cstdint>
#include <random>
#include <string>
#include <string_view>
#include <vector>

namespace {

constexpr size_t dims = 128;     // a fixed extent in supported_dim_list
constexpr size_t vectors = 1024; // 128 * 1024 * 4B = 512 KiB per side, L2-resident
constexpr size_t repeats = 2000;
// The repeats are timed in batches rather than one at a time. A single pass over the
// dataset is a few microseconds, which is close enough to the clock's resolution that the
// per-sample spread would report timer noise instead of machine variance.
constexpr size_t samples = 10;
constexpr size_t repeats_per_sample = repeats / samples;
static_assert(repeats_per_sample > 0, "repeats must be at least samples");

using svs::distance::AVX_AVAILABILITY;

template <typename E> std::vector<E> random_data(std::mt19937& rng, size_t count) {
    auto out = std::vector<E>(count);
    if constexpr (std::is_same_v<E, float>) {
        auto dist = std::uniform_real_distribution<float>(-1, 1);
        for (auto& x : out) {
            x = dist(rng);
        }
    } else if constexpr (std::is_same_v<E, svs::Float16>) {
        auto dist = std::uniform_real_distribution<float>(-1, 1);
        for (auto& x : out) {
            x = svs::Float16(dist(rng));
        }
    } else {
        auto lo = std::is_signed_v<E> ? -128 : 0;
        auto dist = std::uniform_int_distribution<int>(lo, std::is_signed_v<E> ? 127 : 255);
        for (auto& x : out) {
            x = static_cast<E>(dist(rng));
        }
    }
    return out;
}

// Reported as millions of distance computations per second, one rate per repeat so the
// spread is visible. The accumulated result is returned so that nothing in the loop can be
// elided.
template <typename Kernel>
std::pair<isa::Stats, double> measure(Kernel&& kernel, size_t count) {
    double checksum = 0;
    auto rates = std::vector<double>{};
    rates.reserve(samples);
    for (size_t s = 0; s < samples; ++s) {
        auto start = std::chrono::steady_clock::now();
        for (size_t r = 0; r < repeats_per_sample; ++r) {
            checksum += kernel();
        }
        auto elapsed =
            std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
        rates.push_back(static_cast<double>(repeats_per_sample * count) / elapsed / 1e6);
    }
    return {isa::summarize(std::move(rates)), checksum};
}

template <typename Ea, typename Eb>
void run_pair(std::string_view label, std::mt19937& rng) {
    auto query = random_data<Ea>(rng, dims);
    auto dataset = random_data<Eb>(rng, dims * vectors);
    const auto* q = query.data();
    const auto* d = dataset.data();

    double a_norm = 0;
    for (size_t i = 0; i < dims; ++i) {
        a_norm += static_cast<double>(static_cast<float>(q[i])) *
                  static_cast<double>(static_cast<float>(q[i]));
    }
    auto norm = static_cast<float>(std::sqrt(a_norm));

    auto [l2_rate, l2_sum] = measure(
        [&] {
            float accum = 0;
            for (size_t i = 0; i < vectors; ++i) {
                accum += svs::distance::L2::compute<dims>(q, d + i * dims);
            }
            return accum;
        },
        vectors
    );
    auto [ip_rate, ip_sum] = measure(
        [&] {
            float accum = 0;
            for (size_t i = 0; i < vectors; ++i) {
                accum += svs::distance::IP::compute<dims>(q, d + i * dims);
            }
            return accum;
        },
        vectors
    );
    auto [cs_rate, cs_sum] = measure(
        [&] {
            float accum = 0;
            for (size_t i = 0; i < vectors; ++i) {
                accum +=
                    svs::distance::CosineSimilarity::compute<dims>(q, d + i * dims, norm);
            }
            return accum;
        },
        vectors
    );

    // One row per element-type pair: the median rate for each distance, then the spread of
    // the slowest of the three, then the checksum. The checksum must be identical across
    // every ISA level and every machine; it is the correctness half of this benchmark.
    fmt::print(
        "{},{:.1f},{:.1f},{:.1f},{:.4f},{:.6g}\n",
        label,
        l2_rate.median,
        ip_rate.median,
        cs_rate.median,
        std::max(
            {l2_rate.relative_spread(),
             ip_rate.relative_spread(),
             cs_rate.relative_spread()}
        ),
        l2_sum + ip_sum + cs_sum
    );
    std::fflush(stdout);
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fmt::print("Usage: {} <isa_level>\n", argv[0]);
        return 1;
    }
    const std::string level = argv[1];
    isa::select(level);

    fmt::print("# isa={} dims={} vectors={} repeats={}\n", level, dims, vectors, repeats);
    fmt::print(
        "type_pair,l2_Mdist_per_s,ip_Mdist_per_s,cosine_Mdist_per_s,worst_relative_spread,"
        "checksum\n"
    );

    auto rng = std::mt19937(12345);
    run_pair<float, float>("f32xf32", rng);
    run_pair<float, svs::Float16>("f32xf16", rng);
    run_pair<svs::Float16, svs::Float16>("f16xf16", rng);
    run_pair<int8_t, int8_t>("i8xi8", rng);
    run_pair<uint8_t, uint8_t>("u8xu8", rng);
    return 0;
}
