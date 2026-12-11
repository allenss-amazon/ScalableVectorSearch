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

#pragma once

// Per-repeat statistics for the benchmarks in this directory.
//
// A single figure from one timed region hides the variance that matters on these machines:
// a thread pool spinning up, a NUMA-remote page, a frequency change. Each repeat is timed
// separately and reported as a distribution, so a run whose spread is wide enough to
// invalidate the comparison says so rather than averaging it away.

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <vector>

namespace isa {

struct Stats {
    double median{0};
    double min{0};
    double max{0};
    double stddev{0};
    size_t count{0};

    // The spread as a fraction of the median. A rule of thumb for these benchmarks: above
    // about 0.05, look for an interfering process or a thread-placement effect before
    // believing a difference smaller than the spread.
    double relative_spread() const { return median > 0 ? (max - min) / median : 0; }
};

// `samples` is one rate per repeat, in whatever unit the caller measures.
inline Stats summarize(std::vector<double> samples) {
    auto out = Stats{};
    if (samples.empty()) {
        return out;
    }
    std::sort(samples.begin(), samples.end());
    out.count = samples.size();
    out.min = samples.front();
    out.max = samples.back();
    auto middle = samples.size() / 2;
    out.median = (samples.size() % 2 == 0) ? (samples[middle - 1] + samples[middle]) / 2
                                           : samples[middle];

    double sum = 0;
    for (auto x : samples) {
        sum += x;
    }
    double mean = sum / static_cast<double>(samples.size());
    double variance = 0;
    for (auto x : samples) {
        variance += (x - mean) * (x - mean);
    }
    // Sample standard deviation, so a single repeat reports zero spread rather than a
    // division by zero.
    if (samples.size() > 1) {
        out.stddev = std::sqrt(variance / static_cast<double>(samples.size() - 1));
    }
    return out;
}

} // namespace isa
