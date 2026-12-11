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

// svs
#include "svs/core/distance/distance_core.h"
#include "svs/core/distance/simd_utils.h"
#include "svs/lib/avx_detection.h"
#include "svs/lib/float16.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/saveload.h"
#include "svs/lib/static.h"

// stl
#include <cassert>
#include <functional>
#include <iostream>
#include <memory>
#include <span>
#include <type_traits>

// Implementation Notes regarding Intel(R) AVX Extensions
// Top most entry in the bulleted list underneath each type pair <T,U> is the preferred
// implementation based on the available extension.
//
// The vector width used is added as well in case there is an apparent mismatch between
// Intel(R) AVX extension and the preferred vector width due to performance (sometimes,
// smaller vector widths are faster).
//
// Versions for older extensions are implemented as fallbacks.
//
// TODO: Implement testing for non-Intel(R) AVX-512 implementations.
// TODO: Alphabetize implementations.
// TODO: Refactor distance computation implementation to avoid the need to explicitly
// implement kernels for all type combinations.
//
// <float,float>
// - AVX512F, Width 16
// - Intel(R) AVX2, Width 8.
//
// <float,Float16>
// - Intel(R) AVX2, Vector Width 8 (smaller vector width is faster.
// - [[TODO]]: What is the correct check for the `_mm256_cvtph_ps` intrinsic?
//
// <int8_t,float>
// - AVX512F, Vector Width 16 (promotes to float32).
//
// <uint8_t,float>
// - AVX512F, Vector Width 16 (promotes to float32).
//
// <int8_t,int8_t>
// - AVX512VNNI, Width 32
// - AVX512F, Width 16 (promotes to float32).
//
// <uint8_t,uint8_t>
// - AVX512VNNI, Width 32
// - AVX512F, Width 16 (promotes to float32).

namespace svs::distance {

// Forward declare implementation to allow entry point to be near the top.
template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx> struct L2Impl;

// Generic Entry Point
// Call as one of either:
// ```
// (1) L2::compute(a, b, length)
// (2) L2::compute<length>(a, b)
// ```
// Where (2) is when length is known at compile time and (1) is when length is not.
class L2 {
  public:
    template <typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, size_t N) {
#define SVS_L2_TRY_LEVEL(LEVEL, SUPPORTED)                                 \
    if (__builtin_expect(svs::detail::avx_runtime_flags.SUPPORTED(), 1)) { \
        return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute(  \
            a, b, lib::MaybeStatic(N)                                      \
        );                                                                 \
    }
        SVS_FOR_EACH_RUNTIME_ISA(SVS_L2_TRY_LEVEL)
#undef SVS_L2_TRY_LEVEL
        return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, lib::MaybeStatic(N)
        );
    }

    template <size_t N, typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b) {
        // An extent outside `supported_dim_list` has no ahead-of-time kernel, so it is
        // routed to the dynamic-extent one rather than instantiated here.
#define SVS_L2_TRY_LEVEL(LEVEL, SUPPORTED)                                    \
    if (__builtin_expect(svs::detail::avx_runtime_flags.SUPPORTED(), 1)) {    \
        if constexpr (is_dim_supported<N>()) {                                \
            return L2Impl<N, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute(       \
                a, b, lib::MaybeStatic<N>()                                   \
            );                                                                \
        } else {                                                              \
            return L2Impl<Dynamic, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute( \
                a, b, lib::MaybeStatic(N)                                     \
            );                                                                \
        }                                                                     \
    }
        SVS_FOR_EACH_RUNTIME_ISA(SVS_L2_TRY_LEVEL)
#undef SVS_L2_TRY_LEVEL
        return L2Impl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, lib::MaybeStatic<N>()
        );
    }
};

///
/// @brief Functor for computing the square Euclidean distance.
///
/// This is the primary functor for implementing the square Euclidean distance between
/// two vectors in R^n. This functor uses the externally defined
/// \ref compute_distancel2 "compute" method and is thus capable of being extended
/// externally.
///
struct DistanceL2 {
    /// Vectors are more similar if their distance is smaller.
    using compare = std::less<>;

    ///
    /// This functor does not use any local scratch space to assist in computation and
    /// thus may be shared across threads and queries safely.
    ///
    static constexpr bool implicit_broadcast = true;

    // IO
    static constexpr std::string_view name = "squared_l2";
    static bool
    check_load_compatibility(std::string_view schema, svs::lib::Version version) {
        return DistanceSerialization::check_load_compatibility(schema, version);
    }

    lib::SaveTable save() const { return DistanceSerialization::save(name); }
    DistanceL2 static load(const lib::ContextFreeLoadTable& table) {
        // Throws if check fails.
        DistanceSerialization::check_load(table, name);
        return DistanceL2{};
    }
};

inline constexpr bool operator==(DistanceL2, DistanceL2) { return true; }

///
/// @ingroup distance_overload
/// @anchor compute_distancel2
/// @brief Compute the squared Euclidean distance between two vectors in R^n.
///
/// @tparam Ea The element type for each component of the left-hand argument.
/// @tparam Eb The element type for each component of the right-hand argument.
/// @tparam Da The compile-time length of left-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
/// @tparam Db The compile-time length of right-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
///
/// @param a The left-hand vector. Typically, this position is used for the query.
/// @param b The right-hand vector. Typically, this position is used for a dataset vector.
///
/// The base pointers for ``a`` and ``b`` need not be aligned. Mixed types for ``Ea`` and
/// ``Eb`` are supported.
///
/// *Performance Tips*
/// - Specifying the size parameters ``Da`` and ``Db`` can greatly improve performance.
/// - Compiling and executing on an Intel(R) AVX-512 system will improve performance.
///
template <Arithmetic Ea, Arithmetic Eb, size_t Da, size_t Db>
float compute(DistanceL2 /*unused*/, std::span<Ea, Da> a, std::span<Eb, Db> b) {
    assert(a.size() == b.size());
    constexpr size_t extent = lib::extract_extent(Da, Db);
    if constexpr (extent == Dynamic) {
        return L2::compute(a.data(), b.data(), a.size());
    } else {
        return L2::compute<extent>(a.data(), b.data());
    }
}

/////
///// Generic Implementation
/////

template <size_t N, typename Ea, typename Eb>
float generic_l2(
    const Ea* a, const Eb* b, lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
) {
    float result = 0;
    for (size_t i = 0; i < length.size(); ++i) {
        auto temp = static_cast<float>(a[i]) - static_cast<float>(b[i]);
        result += temp * temp;
    }
    return result;
}

template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx> struct L2Impl {
    SVS_NOINLINE static float
    compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length = lib::MaybeStatic<N>()) {
        return generic_l2(a, b, length);
    }
};

/////
///// Intel(R) AVX-512 Implementations
/////

// SIMD accelerated operations that convert both left and right hand arguments to
// ``float`` and perform arithmetic on those floating point operands.
template <size_t SIMDWidth> struct L2FloatOp;

// SIMD accelerated operations that convert both left and right hand arguments to
// ``To`` and perform arithmetic on those integer operands.
template <std::integral To, size_t SIMDWidth> struct L2VNNIOp;

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
#if SVS_AVX512_F

template <> struct L2FloatOp<16> : public svs::simd::ConvertToFloat<16> {
    using parent = svs::simd::ConvertToFloat<16>;
    using mask_t = typename parent::mask_t;

    // Here, we can fill-in the shared init, accumulate, combine, and reduce methods.
    static __m512 init() { return _mm512_setzero_ps(); }

    static __m512 accumulate(__m512 accumulator, __m512 a, __m512 b) {
        auto c = _mm512_sub_ps(a, b);
        return _mm512_fmadd_ps(c, c, accumulator);
    }

    static __m512 accumulate(mask_t m, __m512 accumulator, __m512 a, __m512 b) {
        auto c = _mm512_maskz_sub_ps(m, a, b);
        return _mm512_mask3_fmadd_ps(c, c, accumulator, m);
    }

    static __m512 combine(__m512 x, __m512 y) { return _mm512_add_ps(x, y); }
    static float reduce(__m512 x) { return _mm512_reduce_add_ps(x); }
};

// Small Integers
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_VNNI)
#if SVS_AVX512_VNNI

template <> struct L2VNNIOp<int16_t, 32> : public svs::simd::ConvertForVNNI<int16_t, 32> {
    using parent = svs::simd::ConvertForVNNI<int16_t, 32>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;

    SVS_FORCE_INLINE static reg_t init() { return _mm512_setzero_si512(); }
    SVS_FORCE_INLINE static reg_t accumulate(reg_t accumulator, reg_t a, reg_t b) {
        auto c = _mm512_sub_epi16(a, b);
        return _mm512_dpwssd_epi32(accumulator, c, c);
    }

    SVS_FORCE_INLINE static reg_t
    accumulate(mask_t m, reg_t accumulator, reg_t a, reg_t b) {
        auto c = _mm512_maskz_sub_epi16(m, a, b);
        // `c` already contains zeros, so no need to mask the accumulation operation.
        return _mm512_mask_dpwssd_epi32(accumulator, m, c, c);
    }

    SVS_FORCE_INLINE static reg_t combine(reg_t x, reg_t y) {
        return _mm512_add_epi32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(reg_t x) {
        return lib::narrow_cast<float>(_mm512_reduce_add_epi32(x));
    }
};

// VNNI Dispatching
template <size_t N> struct L2Impl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
        if (__builtin_expect(svs::detail::avx_runtime_flags.is_avx512vnni_supported(), 1)) {
            return simd::generic_simd_op(L2VNNIOp<int16_t, 32>(), a, b, length);
        }
        // fallback to AVX512
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        if (__builtin_expect(svs::detail::avx_runtime_flags.is_avx512vnni_supported(), 1)) {
            return simd::generic_simd_op(L2VNNIOp<int16_t, 32>(), a, b, length);
        }
        // fallback to AVX512
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    }
};

#endif

// Floating and Mixed Types
template <size_t N> struct L2Impl<N, float, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, float, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    };
};

template <size_t N> struct L2Impl<N, float, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    };
};

template <size_t N> struct L2Impl<N, float, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, Float16, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, Float16, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<16>{}, a, b, length);
    };
};

#endif

/////
///// Intel(R) AVX2 Implementations
/////

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
SVS_VALIDATE_BOOL_ENV(SVS_AVX2)
#if !SVS_AVX512_F && SVS_AVX2

template <> struct L2FloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    static constexpr size_t simd_width = 8;

    // Here, we can fill-in the shared init, accumulate, combine, and reduce methods.
    static __m256 init() { return _mm256_setzero_ps(); }

    static __m256 accumulate(__m256 accumulator, __m256 a, __m256 b) {
        auto c = _mm256_sub_ps(a, b);
        return _mm256_fmadd_ps(c, c, accumulator);
    }

    static __m256 accumulate(mask_t /*m*/, __m256 accumulator, __m256 a, __m256 b) {
        // For AVX2, masking is handled in the load operations
        auto c = _mm256_sub_ps(a, b);
        return _mm256_fmadd_ps(c, c, accumulator);
    }

    static __m256 combine(__m256 x, __m256 y) { return _mm256_add_ps(x, y); }
    static float reduce(__m256 x) { return simd::_mm256_reduce_add_ps(x); }
};

template <size_t N> struct L2Impl<N, float, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, Float16, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, float, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, float, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct L2Impl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
    }
};

#endif

/////
///// Arm Advanced SIMD Implementations
/////

SVS_VALIDATE_BOOL_ENV(SVS_NEON)
#if SVS_NEON

// Eight lanes, the same width the Intel(R) AVX2 kernel uses, so that the two agree
// bit-for-bit; svs/core/distance/simd_utils_neon.h records why that is worth having.
template <> struct L2FloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    using reg_t = svs::simd::float32x8_t;
    static constexpr size_t simd_width = 8;

    static reg_t init() { return simd::setzero_f32x8(); }

    static reg_t accumulate(reg_t accumulator, reg_t a, reg_t b) {
        auto c = simd::sub_f32x8(a, b);
        return simd::fmadd_f32x8(c, c, accumulator);
    }

    static reg_t accumulate(mask_t /*m*/, reg_t accumulator, reg_t a, reg_t b) {
        // As for Intel(R) AVX2, masking is handled in the load operations: the inactive
        // lanes hold zero, so their contribution is already zero.
        auto c = simd::sub_f32x8(a, b);
        return simd::fmadd_f32x8(c, c, accumulator);
    }

    static reg_t combine(reg_t x, reg_t y) { return simd::add_f32x8(x, y); }
    static float reduce(reg_t x) { return simd::reduce_add_f32x8(x); }
};

// Integer kernels, the counterpart of the Intel(R) AVX-512 VNNI ones.
template <std::integral To, size_t SIMDWidth> struct L2DotProdOp;

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

///
/// Squared Euclidean distance between 8-bit operands, accumulated in integers.
///
/// UDOT squares and sums four lanes per 32-bit accumulator lane with no intermediate
/// rounding, so the result is exact and matches the Intel(R) AVX-512 VNNI kernel, which is
/// likewise exact. The 32-bit accumulator is the bound: each term is at most 255^2, so a
/// vector of more than 2^32 / 255^2, about 66000, elements can wrap it. Every extent in
/// `supported_dim_list` is far below that, and the x86 kernel carries the same bound at
/// half the headroom, its accumulator being signed.
///
/// Both operand types reach UDOT through the absolute difference, because |a - b| is at
/// most 255 for 8-bit operands and so always fits an unsigned 8-bit lane -- the squaring
/// makes the sign irrelevant.
///
template <>
struct L2DotProdOp<uint8_t, 16> : public svs::simd::ConvertForDotProd<uint8_t, 16> {
    using parent = svs::simd::ConvertForDotProd<uint8_t, 16>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;
    using accum_t = uint32x4_t;

    SVS_FORCE_INLINE static accum_t init() { return vdupq_n_u32(0); }

    SVS_FORCE_INLINE static accum_t accumulate(accum_t accumulator, reg_t a, reg_t b) {
        auto difference = vabdq_u8(a, b);
        return vdotq_u32(accumulator, difference, difference);
    }

    SVS_FORCE_INLINE static accum_t
    accumulate(mask_t /*m*/, accum_t accumulator, reg_t a, reg_t b) {
        // The loads zero the inactive lanes, whose difference is then zero.
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t combine(accum_t x, accum_t y) {
        return vaddq_u32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(accum_t x) {
        return lib::narrow_cast<float>(vaddvq_u32(x));
    }
};

/// As `L2DotProdOp<uint8_t, 16>`, with the signed operands biased into unsigned form
/// first, because SABD cannot represent the difference.
template <>
struct L2DotProdOp<int8_t, 16> : public svs::simd::ConvertForDotProd<int8_t, 16> {
    using parent = svs::simd::ConvertForDotProd<int8_t, 16>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;
    using accum_t = uint32x4_t;

    SVS_FORCE_INLINE static accum_t init() { return vdupq_n_u32(0); }

    SVS_FORCE_INLINE static accum_t accumulate(accum_t accumulator, reg_t a, reg_t b) {
        // SABD cannot be used directly: |a - b| reaches 255, which no signed 8-bit lane
        // holds. Flipping the sign bit maps the signed value v to the unsigned v + 128,
        // which leaves every difference unchanged and puts both operands in range for
        // UABD.
        const uint8x16_t sign_bit = vdupq_n_u8(0x80);
        auto difference = vabdq_u8(
            veorq_u8(vreinterpretq_u8_s8(a), sign_bit),
            veorq_u8(vreinterpretq_u8_s8(b), sign_bit)
        );
        return vdotq_u32(accumulator, difference, difference);
    }

    SVS_FORCE_INLINE static accum_t
    accumulate(mask_t /*m*/, accum_t accumulator, reg_t a, reg_t b) {
        // The loads zero the inactive lanes, whose difference is then zero.
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t combine(accum_t x, accum_t y) {
        return vaddq_u32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(accum_t x) {
        return lib::narrow_cast<float>(vaddvq_u32(x));
    }
};

#endif

// Selects the op for one element-type pair at the dot-product level. The two 8-bit integer
// pairs have an exact integer kernel; every other pair -- including the mixed ones, where
// one side is wider than 8 bits -- has no integer form and converts to `float`. Written as
// an overload set so that the type-pair list stays in one place: partial ordering picks
// the 8-bit overloads, and the generic one covers the rest.
SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

template <size_t N>
SVS_FORCE_INLINE float
l2_neon_dotprod(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(L2DotProdOp<int8_t, 16>{}, a, b, length);
}

template <size_t N>
SVS_FORCE_INLINE float
l2_neon_dotprod(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(L2DotProdOp<uint8_t, 16>{}, a, b, length);
}

template <typename Ea, typename Eb, size_t N>
SVS_FORCE_INLINE float
l2_neon_dotprod(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);
}

#endif

#include "svs/multi-arch/arm/preprocessor.h"

// One kernel per element-type pair at each Arm ISA level. Every pair is covered:
// `ConvertToFloat<8>` loads all four element types, so the floating-point op serves any
// combination of them, and no pair is left on the scalar fallback.
#define SVS_L2_NEON_KERNEL(Ea, Eb, ...)                                    \
    template <size_t N> struct L2Impl<N, Ea, Eb, AVX_AVAILABILITY::NEON> { \
        SVS_NOINLINE static float                                          \
        compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {    \
            return simd::generic_simd_op(L2FloatOp<8>{}, a, b, length);    \
        }                                                                  \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_L2_NEON_KERNEL)
#undef SVS_L2_NEON_KERNEL

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

#define SVS_L2_NEON_DOTPROD_KERNEL(Ea, Eb, ...)                                    \
    template <size_t N> struct L2Impl<N, Ea, Eb, AVX_AVAILABILITY::NEON_DOTPROD> { \
        SVS_NOINLINE static float                                                  \
        compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {            \
            return l2_neon_dotprod(a, b, length);                                  \
        }                                                                          \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_L2_NEON_DOTPROD_KERNEL)
#undef SVS_L2_NEON_DOTPROD_KERNEL

#endif

SVS_VALIDATE_BOOL_ENV(SVS_NEON_FHM)
#if SVS_NEON_FHM

// FEAT_FHM buys nothing here. FMLAL multiplies two binary16 operands, and squared Euclidean
// distance needs their difference first; taking that difference in half precision would
// round it, and expanding to a*a - 2*a*b + b*b to reach the multiplies would cancel
// catastrophically for the near neighbours this kernel exists to rank. So the level's L2
// kernels are the dot-product level's, whose instructions are available here too.
#define SVS_L2_NEON_FHM_KERNEL(Ea, Eb, ...)                                        \
    template <size_t N> struct L2Impl<N, Ea, Eb, AVX_AVAILABILITY::NEON_FHM> {      \
        SVS_NOINLINE static float                                                   \
        compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {             \
            return l2_neon_dotprod(a, b, length);                                   \
        }                                                                           \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_L2_NEON_FHM_KERNEL)
#undef SVS_L2_NEON_FHM_KERNEL

#endif

#endif

SVS_VALIDATE_BOOL_ENV(SVS_TARGET_X86_64)
SVS_VALIDATE_BOOL_ENV(SVS_TARGET_AARCH64)
#if SVS_TARGET_X86_64

#include "svs/core/distance/dispatch_surface.h" // generated by cmake configure
#include "svs/multi-arch/x86/preprocessor.h"

// Declare L2 kernels for all supported <dim, avx_level> combinations
#define SVS_L2_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_L2(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_L2_EXTERN)
#undef SVS_L2_EXTERN

#elif SVS_TARGET_AARCH64

#include "svs/core/distance/dispatch_surface_arm.h" // generated by cmake configure
#include "svs/multi-arch/arm/preprocessor.h"

// Declare L2 kernels for all supported <dim, isa_level> combinations
#define SVS_L2_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_L2(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_L2_EXTERN)
#undef SVS_L2_EXTERN

#endif

} // namespace svs::distance
