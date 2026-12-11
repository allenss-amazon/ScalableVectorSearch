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

// Prints the exact bit pattern of every kernel result for a fixed input, so the same
// program run on two machines shows whether their kernels agree bit for bit.

#include "isa_levels.h"
#include "svs/core/distance/cosine.h"
#include "svs/core/distance/euclidean.h"
#include "svs/core/distance/inner_product.h"

#include "svs/lib/avx_detection.h"
#include "svs/lib/float16.h"

#include "fmt/core.h"

#include <cmath>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <vector>

namespace {

// A fixed bit-exact generator, so both machines see byte-identical inputs. The values are
// built from integers and scaled by a power of two, which is exact in binary32.
uint32_t next(uint32_t& state) {
    state = state * 1664525U + 1013904223U;
    return state >> 8;
}

template <typename E> std::vector<E> make(uint32_t& state, size_t count) {
    auto out = std::vector<E>(count);
    for (auto& x : out) {
        auto raw = static_cast<int32_t>(next(state) % 2048) - 1024;
        if constexpr (std::is_same_v<E, float>) {
            x = static_cast<float>(raw) * 0x1p-10F;
        } else if constexpr (std::is_same_v<E, svs::Float16>) {
            x = svs::Float16(static_cast<float>(raw) * 0x1p-10F);
        } else if constexpr (std::is_same_v<E, uint8_t>) {
            x = static_cast<uint8_t>(raw + 1024) & 0xFF;
        } else {
            x = static_cast<int8_t>((raw + 1024) & 0xFF);
        }
    }
    return out;
}

uint32_t bits(float x) {
    uint32_t out;
    std::memcpy(&out, &x, sizeof(out));
    return out;
}

template <typename Ea, typename Eb> void run(std::string_view label, uint32_t& state) {
    for (size_t length : {1, 7, 8, 17, 64, 100, 128, 160, 223, 768}) {
        auto a = make<Ea>(state, length);
        auto b = make<Eb>(state, length);
        float norm = 0;
        for (size_t i = 0; i < length; ++i) {
            auto v = static_cast<float>(a[i]);
            norm += v * v;
        }
        norm = std::sqrt(norm);
        auto l2 = svs::distance::L2::compute(a.data(), b.data(), length);
        auto ip = svs::distance::IP::compute(a.data(), b.data(), length);
        auto cs =
            svs::distance::CosineSimilarity::compute(a.data(), b.data(), norm, length);
        fmt::print(
            "{:>8} n={:<4} l2=0x{:08x} ip=0x{:08x} cs=0x{:08x}\n",
            label,
            length,
            bits(l2),
            bits(ip),
            bits(cs)
        );
    }
}

} // namespace

int main(int argc, char** argv) {
    if (argc != 2) {
        fmt::print("Usage: {} <isa_level>\n", argv[0]);
        return 1;
    }
    isa::select(argv[1]);
    uint32_t state = 0x5EED5EEDU;
    run<float, float>("f32xf32", state);
    run<float, svs::Float16>("f32xf16", state);
    run<svs::Float16, svs::Float16>("f16xf16", state);
    run<float, int8_t>("f32xi8", state);
    run<int8_t, int8_t>("i8xi8", state);
    run<uint8_t, uint8_t>("u8xu8", state);
    return 0;
}
