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

// The ISA level table shared by the benchmark programs.
//
// Each program forces one level on so that a machine supporting several can be measured at
// each of them, which is what makes the "unoptimized vs optimized on the same machine"
// comparison possible. The library never does this: it reads the CPU's real capabilities
// and selects accordingly.
//
// Forcing a level the CPU cannot execute does not fall back -- it faults on the first
// kernel, since the instructions are simply absent. So a request is checked against the
// real capabilities, which have to be read before they are overwritten.

#include "svs/lib/avx_detection.h"

#include "fmt/core.h"

#include <cstdlib>
#include <string_view>

namespace isa {

struct Level {
    std::string_view name;
    bool avx2, avx512f, avx512vnni, neon, neon_dotprod, neon_fhm;
};

inline constexpr Level levels[] = {
    {"none", false, false, false, false, false, false},
    {"avx2", true, false, false, false, false, false},
    {"avx512", true, true, false, false, false, false},
    {"avx512vnni", true, true, true, false, false, false},
    {"neon", false, false, false, true, false, false},
    {"neon_dotprod", false, false, false, true, true, false},
    {"neon_fhm", false, false, false, true, true, true},
};

// Each capability is probed rather than called outright, because these programs are also
// built against a tree that has no Arm queries at all -- that tree being the "before" side
// of the comparison. A query the tree does not define reads as unsupported, which is the
// right answer: a level it cannot express is a level it cannot run.
//
// The probe takes the flags as a template parameter so that the `requires` is checked
// against a dependent type; written against the concrete type, a missing member is a hard
// error rather than a false answer.
#define SVS_BENCH_DEFINE_PROBE(probe_name, query)                   \
    template <typename Flags> bool probe_name(const Flags& flags) { \
        if constexpr (requires { flags.query(); }) {                \
            return flags.query();                                   \
        } else {                                                    \
            return false;                                           \
        }                                                           \
    }

SVS_BENCH_DEFINE_PROBE(probe_avx2, is_avx2_supported)
SVS_BENCH_DEFINE_PROBE(probe_avx512f, is_avx512f_supported)
SVS_BENCH_DEFINE_PROBE(probe_avx512vnni, is_avx512vnni_supported)
SVS_BENCH_DEFINE_PROBE(probe_neon, is_neon_supported)
SVS_BENCH_DEFINE_PROBE(probe_neon_dotprod, is_neon_dotprod_supported)
SVS_BENCH_DEFINE_PROBE(probe_neon_fhm, is_neon_fhm_supported)

// Snapshot of what the CPU actually supports, taken once before anything is overwritten.
struct Actual {
    bool avx2 = probe_avx2(svs::detail::avx_runtime_flags);
    bool avx512f = probe_avx512f(svs::detail::avx_runtime_flags);
    bool avx512vnni = probe_avx512vnni(svs::detail::avx_runtime_flags);
    bool neon = probe_neon(svs::detail::avx_runtime_flags);
    bool neon_dotprod = probe_neon_dotprod(svs::detail::avx_runtime_flags);
    bool neon_fhm = probe_neon_fhm(svs::detail::avx_runtime_flags);
};

inline const Actual& actual() {
    static const Actual value{};
    return value;
}

template <typename Flags> void assign(Flags& flags, const Level& level) {
    if constexpr (requires { flags.avx2; }) {
        flags.avx2 = level.avx2;
        flags.avx512f = level.avx512f;
        flags.avx512vnni = level.avx512vnni;
    }
    if constexpr (requires { flags.neon; }) {
        flags.neon = level.neon;
        flags.neon_dotprod = level.neon_dotprod;
    }
    if constexpr (requires { flags.neon_fhm; }) {
        flags.neon_fhm = level.neon_fhm;
    }
}

// Exits rather than returning an error: every caller would only exit anyway, and running on
// after a rejected level would silently report the wrong configuration's numbers.
inline void select(std::string_view name) {
    const Level* found = nullptr;
    for (const auto& level : levels) {
        if (level.name == name) {
            found = &level;
        }
    }
    if (found == nullptr) {
        fmt::print(stderr, "Unknown ISA level '{}'. Known levels:", name);
        for (const auto& level : levels) {
            fmt::print(stderr, " {}", level.name);
        }
        fmt::print(stderr, "\n");
        std::exit(2);
    }

    const auto& have = actual();
    auto missing = [&](bool wanted, bool present, std::string_view feature) {
        if (wanted && !present) {
            fmt::print(
                stderr,
                "ISA level '{}' needs {}, which this build cannot confirm -- either the "
                "CPU does not report it or this tree has no kernels for it. Forcing it "
                "would execute instructions the CPU may not implement.\n",
                name,
                feature
            );
            return true;
        }
        return false;
    };
    bool unsupported = missing(found->avx2, have.avx2, "AVX2") |
                       missing(found->avx512f, have.avx512f, "AVX-512 foundation") |
                       missing(found->avx512vnni, have.avx512vnni, "AVX-512 VNNI") |
                       missing(found->neon, have.neon, "Advanced SIMD") |
                       missing(found->neon_dotprod, have.neon_dotprod, "FEAT_DotProd") |
                       missing(found->neon_fhm, have.neon_fhm, "FEAT_FHM");
    if (unsupported) {
        std::exit(3);
    }

    assign(
        const_cast<svs::detail::AVXRuntimeFlags&>(svs::detail::avx_runtime_flags), *found
    );
}

} // namespace isa
