/*
 * Copyright 2023 Intel Corporation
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

// lib
#include "svs/lib/meta.h"
#include "svs/lib/saveload.h"
#include "svs/lib/type_traits.h"

#include <cmath>
#include <span>

namespace svs::distance {

// The ISA levels a distance kernel can be specialized for. Named for the x86 extensions
// it first described; the AArch64 levels were added to the same enumeration because the
// kernel templates, the ahead-of-time instantiation macros, and the dispatch surface are
// all keyed on it, and downstream code already instantiates kernels through that key.
//
// NONE is the portable scalar fallback and is always reachable. Enumerators for a
// different target than the one being compiled for are never selected: the predicates in
// SVS_FOR_EACH_RUNTIME_ISA below answer false for them.
enum class AVX_AVAILABILITY { NONE, AVX2, AVX512, NEON, NEON_DOTPROD, NEON_FHM };

// The runtime ISA preference order, strongest level first, and the only place it is
// written down. `M(LEVEL, PREDICATE)` is expanded once per level that the target can
// reach, where PREDICATE names the svs::detail::AVXRuntimeFlags query that guards it.
//
// Each expansion is expected to return, so a call site ends the chain itself with the
// AVX_AVAILABILITY::NONE kernel. That makes a target with no SIMD level -- the empty
// expansion -- fall through to the scalar kernel rather than to an unreachable case.
#if defined(__x86_64__)
#define SVS_FOR_EACH_RUNTIME_ISA(M) \
    M(AVX512, is_avx512f_supported) \
    M(AVX2, is_avx2_supported)      \
    /* end */
#elif defined(__aarch64__)
#define SVS_FOR_EACH_RUNTIME_ISA(M)            \
    M(NEON_FHM, is_neon_fhm_supported)         \
    M(NEON_DOTPROD, is_neon_dotprod_supported) \
    M(NEON, is_neon_supported)                 \
    /* end */
#else
// No SIMD kernels exist for this target; every call site falls through to NONE.
#define SVS_FOR_EACH_RUNTIME_ISA(M) /* end */
#endif

constexpr std::array<size_t, 9> supported_dim_list{
    64, 96, 100, 128, 160, 200, 512, 768, svs::Dynamic};

template <size_t N> constexpr bool is_dim_supported() {
    for (auto i : supported_dim_list) {
        if (i == N) {
            return true;
        }
    }
    return false;
}

using default_accum_type = float;

template <Arithmetic Accum, typename T, size_t Extent>
Accum norm_square(lib::Type<Accum> /*unused*/, std::span<T, Extent> data) {
    Accum accum{0};
    for (const auto& i : data) {
        accum += i * i;
    }
    return accum;
}

template <Arithmetic Accum, typename T, size_t Extent>
Accum norm(lib::Type<Accum> type, std::span<T, Extent> data) {
    return std::sqrt(norm_square(type, data));
}

template <typename T, size_t Extent>
default_accum_type norm_square(std::span<T, Extent> data) {
    return norm_square(lib::Type<default_accum_type>(), data);
}

template <typename T, size_t Extent> default_accum_type norm(std::span<T, Extent> data) {
    return norm(lib::Type<default_accum_type>(), data);
}

struct DistanceSerialization {
    static constexpr lib::Version save_version = lib::Version{0, 0, 0};
    static constexpr std::string_view serialization_schema = "builtin_distance_function";

    static bool check_load_compatibility(std::string_view schema, lib::Version version) {
        return schema == serialization_schema && version == save_version;
    }

    static lib::SaveTable save(std::string_view name) {
        return lib::SaveTable(serialization_schema, save_version, {SVS_LIST_SAVE(name)});
    }

    static void
    check_load(const lib::ContextFreeLoadTable& table, std::string_view expected) {
        auto retrieved = lib::load_at<std::string>(table, "name");
        if (retrieved != expected) {
            throw ANNEXCEPTION(
                "Loading error. Expected name {}. Instead, got {}.", expected, retrieved
            );
        }
    }
};

} // namespace svs::distance
