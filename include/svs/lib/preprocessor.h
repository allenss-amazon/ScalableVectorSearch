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

#include <cstddef>
#include <limits>

namespace svs::preprocessor::detail {

// consteval functions for working with preprocessor defines.
// See the discussion here: https://discourse.llvm.org/t/rfc-llvm-libc-tuning/67980
// for some context.

// Compile time string length.
// Provided pointer must not be null.
consteval long long strlen(const char* ptr) {
    const auto* head = ptr;
    while (*head != '\0') {
        ++head;
    }
    return head - ptr;
}
// char* string is not null and has length 1.
consteval bool is_valid(const char* ptr) { return (ptr != nullptr) && (strlen(ptr) == 1); }
consteval bool is_one_or_zero(const char* ptr) {
    return is_valid(ptr) && ((*ptr == '0') || *ptr == '1');
}

} // namespace svs::preprocessor::detail

#define SVS_EVALUATE_AND_STRINGIZE(expr) #expr

// Ensure that the macro `macro` has been defined externally and is either 0 or 1.
#define SVS_VALIDATE_BOOL_ENV(macro)                                                  \
    static_assert(                                                                    \
        svs::preprocessor::detail::is_one_or_zero(SVS_EVALUATE_AND_STRINGIZE(macro)), \
        #macro " should be either 0 or 1"                                             \
    );

// Mark functions as "noinline"
#define SVS_NOINLINE [[gnu::noinline]]

// Selectively apply the `[[gnu::noinline]]` attribute.
#if defined(__clang__)
#define SVS_CLANG_NOINLINE SVS_NOINLINE
#else
#define SVS_CLANG_NOINLINE
#endif

#if defined(__GNUC__)
#define SVS_GCC_NOINLINE SVS_NOINLINE
#else
#define SVS_GCC_NOINLINE
#endif

#define SVS_UNUSED_ATTRIBUTE __attribute__((unused))
// Prefix the variable with "unused" to that if it ever *IS* used by the function that
// we get a compiler error.
//
// Doxygen needs to explicitly define this macro in order to process the code correctly.
#define SVS_UNUSED(x) unused_##x SVS_UNUSED_ATTRIBUTE

// Force inline
#if defined(__DOXYGEN__)
// Doxygen gets confused by `__attribute__((always_inline))`, so disable it when we're
// building to documentation to remove a warning.
#define SVS_FORCE_INLINE
#else
#define SVS_FORCE_INLINE __attribute__((always_inline)) inline
#endif

#define SVS_FWD(x) static_cast<decltype(x)&&>(x)

#define SVS_CHAIN_SETTER_(type, name)      \
    type& name(decltype(name##_) arg)& {   \
        name##_ = arg;                     \
        return *this;                      \
    }                                      \
    type&& name(decltype(name##_) arg)&& { \
        name##_ = arg;                     \
        return std::move(*this);           \
    }

#define SVS_CHAIN_SETTER_TYPED_(type, argtype, name) \
    type& name(argtype arg)& {                       \
        name##_ = SVS_FWD(arg);                      \
        return *this;                                \
    }                                                \
    type&& name(argtype arg)&& {                     \
        name##_ = SVS_FWD(arg);                      \
        return std::move(*this);                     \
    }

/////
///// Optional flags
/////
#if defined(SVS_ENABLE_OMP)
#define SVS_OMP 1
#else
#define SVS_OMP 0
#endif

/////
///// Target architecture
/////

// Switching ifdefs to boolean defs helps reduce the probability of mistyping; see the
// note on the Intel(R) AVX extensions below.

// Targets with the x86 intrinsic headers and the Intel(R) AVX extension macros.
#if defined(__i386__) || defined(__x86_64__)
#define SVS_TARGET_X86 1
#else
#define SVS_TARGET_X86 0
#endif

// 64-bit x86 specifically. The ahead-of-time distance-kernel dispatch surface is built
// only here: cmake/multi-arch.cmake is included for this target alone, so a 32-bit x86
// build has no translation unit defining those kernels and must not declare them
// `extern template`.
#if defined(__x86_64__)
#define SVS_TARGET_X86_64 1
#else
#define SVS_TARGET_X86_64 0
#endif

// 64-bit Arm, where Advanced SIMD (NEON) is part of the base ABI.
#if defined(__aarch64__)
#define SVS_TARGET_AARCH64 1
#else
#define SVS_TARGET_AARCH64 0
#endif

/////
///// Intel(R) AVX extensions
/////

namespace svs::arch {
// Switching ifdefs to boolean defs helps reduce the probability of mistyping.

// Most 32-bit and 64-bit Intel(R) AVX instructions.
// - 512 bit registers
// - operation masks
// - broadcasting
// - embedded rounding and exception control.
#if defined(__AVX512F__)
#define SVS_AVX512_F 1
inline constexpr bool have_avx512_f = true;
#else
#define SVS_AVX512_F 0
inline constexpr bool have_avx512_f = false;
#endif

// Extends Intel(R) AVX-512 operations to 128-bit and 256-bit registers.
#if defined(__AVX512VL__)
#define SVS_AVX512_VL 1
inline constexpr bool have_avx512_vl = true;
#else
#define SVS_AVX512_VL 0
inline constexpr bool have_avx512_vl = true;
#endif

// 8-bit and 16-bit integer operations for Intel(R) AVX-512.
#if defined(__AVX512BW__)
#define SVS_AVX512_BW 1
inline constexpr bool have_avx512_bw = true;
#else
#define SVS_AVX512_BW 0
inline constexpr bool have_avx512_bw = false;
#endif

// Vector instruction for deep learning.
#if defined(__AVX512VNNI__)
#define SVS_AVX512_VNNI 1
inline constexpr bool have_avx512_vnni = true;
#else
#define SVS_AVX512_VNNI 0
inline constexpr bool have_avx512_vnni = false;
#endif

// 256-bit Intel(R) AVX instruction set.
#if defined(__AVX2__)
#define SVS_AVX2 1
inline constexpr bool have_avx512_avx2 = true;
#else
#define SVS_AVX2 0
inline constexpr bool have_avx512_avx2 = true;
#endif

/////
///// Arm Advanced SIMD extensions
/////

// Advanced SIMD (NEON): 128-bit registers with fused multiply-add on 32-bit floats.
#if defined(__ARM_NEON)
#define SVS_NEON 1
inline constexpr bool have_neon = true;
#else
#define SVS_NEON 0
inline constexpr bool have_neon = false;
#endif

// FEAT_DotProd: the SDOT/UDOT 8-bit integer dot product. Reached through
// `-march=...+dotprod`, so this is set per translation unit, not per build.
#if defined(__ARM_FEATURE_DOTPROD)
#define SVS_NEON_DOTPROD 1
inline constexpr bool have_neon_dotprod = true;
#else
#define SVS_NEON_DOTPROD 0
inline constexpr bool have_neon_dotprod = false;
#endif

// FEAT_FHM: the FMLAL/FMLAL2 widening half-precision multiply-add. Reached through
// `-march=...+fp16fml`, so this too is set per translation unit.
#if defined(__ARM_FEATURE_FP16_FML)
#define SVS_NEON_FHM 1
inline constexpr bool have_neon_fhm = true;
#else
#define SVS_NEON_FHM 0
inline constexpr bool have_neon_fhm = false;
#endif

} // namespace svs::arch

namespace svs {
// Maximum values used as default initializers
inline constexpr size_t UNSIGNED_INTEGER_PLACEHOLDER = std::numeric_limits<size_t>::max();
inline constexpr float FLOAT_PLACEHOLDER = std::numeric_limits<float>::max();
inline constexpr size_t VAMANA_GRAPH_MAX_DEGREE_DEFAULT = 32;
inline constexpr size_t VAMANA_WINDOW_SIZE_DEFAULT = 200;
inline constexpr bool VAMANA_USE_FULL_SEARCH_HISTORY_DEFAULT = true;
inline constexpr float VAMANA_ALPHA_MINIMIZE_DEFAULT = 1.2;
inline constexpr float VAMANA_ALPHA_MAXIMIZE_DEFAULT = 0.95;
inline constexpr double INVALID_DISTANCE = std::numeric_limits<double>::quiet_NaN();

// Default value used for extra search buffer capacity in the batch iterator.
inline constexpr size_t ITERATOR_EXTRA_BUFFER_CAPACITY_DEFAULT = 100;
} // namespace svs
