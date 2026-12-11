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
#include <functional>
#include <iostream>
#include <memory>
#include <type_traits>

namespace svs::distance {
// Forward declare implementation to allow entry point to be near the top.
template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx> struct IPImpl;

// Generic Entry Point
// Call as one of either:
// ```
// (1) IP::compute(a, b, length)
// (2) IP::compute<length>(a, b)
// ```
// Where (2) is when length is known at compile time and (1) is when length is not.
class IP {
  public:
    template <typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, size_t N) {
#define SVS_IP_TRY_LEVEL(LEVEL, SUPPORTED)                                 \
    if (__builtin_expect(svs::detail::avx_runtime_flags.SUPPORTED(), 1)) { \
        return IPImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute(  \
            a, b, lib::MaybeStatic(N)                                      \
        );                                                                 \
    }
        SVS_FOR_EACH_RUNTIME_ISA(SVS_IP_TRY_LEVEL)
#undef SVS_IP_TRY_LEVEL
        return IPImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, lib::MaybeStatic(N)
        );
    }

    template <size_t N, typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b) {
        // An extent outside `supported_dim_list` has no ahead-of-time kernel, so it is
        // routed to the dynamic-extent one rather than instantiated here.
#define SVS_IP_TRY_LEVEL(LEVEL, SUPPORTED)                                    \
    if (__builtin_expect(svs::detail::avx_runtime_flags.SUPPORTED(), 1)) {    \
        if constexpr (is_dim_supported<N>()) {                                \
            return IPImpl<N, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute(       \
                a, b, lib::MaybeStatic<N>()                                   \
            );                                                                \
        } else {                                                              \
            return IPImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute( \
                a, b, lib::MaybeStatic(N)                                     \
            );                                                                \
        }                                                                     \
    }
        SVS_FOR_EACH_RUNTIME_ISA(SVS_IP_TRY_LEVEL)
#undef SVS_IP_TRY_LEVEL
        return IPImpl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, lib::MaybeStatic<N>()
        );
    }
};

///
/// @brief Functor for computing the Inner Product.
///
/// This is the primary functor for implementing the Inner Product similarity between
/// two vectors in R^n. This functor uses the externally defined
/// \ref compute_distanceip "compute" method and is thus capable of being extended
/// externally.
///
struct DistanceIP {
    /// Vectors are more similar if their similarity is greater.
    using compare = std::greater<>;

    ///
    /// This functor does not use any local scratch space to assist in computation and
    /// thus may be shared across threads and queries safely.
    ///
    static constexpr bool implicit_broadcast = true;

    // IO
    static constexpr std::string_view name = "inner_product";

    static bool
    check_load_compatibility(std::string_view schema, svs::lib::Version version) {
        return DistanceSerialization::check_load_compatibility(schema, version);
    }

    lib::SaveTable save() const { return DistanceSerialization::save(name); }
    DistanceIP static load(const lib::ContextFreeLoadTable& table) {
        // Throws if retrieved name is incorrect.
        DistanceSerialization::check_load(table, name);
        return DistanceIP();
    }
};

inline constexpr bool operator==(DistanceIP, DistanceIP) { return true; }

///
/// @ingroup distance_overload
/// @anchor compute_distanceip
/// @brief Compute the Inner Product similarity between two vectors in R^n.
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
float compute(DistanceIP /*unused*/, std::span<Ea, Da> a, std::span<Eb, Db> b) {
    assert(a.size() == b.size());
    constexpr size_t extent = lib::extract_extent(Da, Db);
    if constexpr (extent == Dynamic) {
        return IP::compute(a.data(), b.data(), a.size());
    } else {
        return IP::compute<extent>(a.data(), b.data());
    }
}

/////
///// Generic Implementation
/////

template <size_t N, typename Ea, typename Eb>
float generic_ip(
    const Ea* a, const Eb* b, lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
) {
    float result = 0;
    for (size_t i = 0; i < length.size(); ++i) {
        result += static_cast<float>(a[i]) * static_cast<float>(b[i]);
    }
    return result;
}

template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx> struct IPImpl {
    SVS_NOINLINE static float
    compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length = lib::MaybeStatic<N>()) {
        return generic_ip(a, b, length);
    }
};

/////
///// Intel(R) AVX-512 Implementations
/////

// Shared implementation among those that use floating-point arithmetic.
template <size_t SIMDWidth> struct IPFloatOp;

// SIMD accelerated operations that convert both left and right hand arguments to
// ``To`` and perform arithmetic on those integer operands.
template <std::integral To, size_t SIMDWidth> struct IPVNNIOp;

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
#if SVS_AVX512_F

template <> struct IPFloatOp<16> : public svs::simd::ConvertToFloat<16> {
    using parent = svs::simd::ConvertToFloat<16>;
    using mask_t = typename parent::mask_t;

    // Here, we can fill-in the shared init, accumulate, combine, and reduce methods.
    static __m512 init() { return _mm512_setzero_ps(); }

    static __m512 accumulate(__m512 accumulator, __m512 a, __m512 b) {
        return _mm512_fmadd_ps(a, b, accumulator);
    }

    static __m512 accumulate(mask_t m, __m512 accumulator, __m512 a, __m512 b) {
        return _mm512_mask3_fmadd_ps(a, b, accumulator, m);
    }

    static __m512 combine(__m512 x, __m512 y) { return _mm512_add_ps(x, y); }
    static float reduce(__m512 x) { return _mm512_reduce_add_ps(x); }
};

// Small Integers
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_VNNI)
#if SVS_AVX512_VNNI

template <> struct IPVNNIOp<int16_t, 32> : public svs::simd::ConvertForVNNI<int16_t, 32> {
    using parent = svs::simd::ConvertForVNNI<int16_t, 32>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;

    SVS_FORCE_INLINE static reg_t init() { return _mm512_setzero_si512(); }
    SVS_FORCE_INLINE static reg_t accumulate(__m512i accumulator, __m512i a, __m512i b) {
        return _mm512_dpwssd_epi32(accumulator, a, b);
    }

    SVS_FORCE_INLINE static reg_t
    accumulate(mask_t m, reg_t accumulator, reg_t a, reg_t b) {
        return _mm512_mask_dpwssd_epi32(accumulator, m, a, b);
    }

    SVS_FORCE_INLINE static reg_t combine(reg_t x, reg_t y) {
        return _mm512_add_epi32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(reg_t x) {
        return lib::narrow_cast<float>(_mm512_reduce_add_epi32(x));
    }
};

// VNNI Dispatching
template <size_t N> struct IPImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
        if (__builtin_expect(svs::detail::avx_runtime_flags.is_avx512vnni_supported(), 1)) {
            return simd::generic_simd_op(IPVNNIOp<int16_t, 32>(), a, b, length);
        }
        // fallback to AVX512
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        if (__builtin_expect(svs::detail::avx_runtime_flags.is_avx512vnni_supported(), 1)) {
            return simd::generic_simd_op(IPVNNIOp<int16_t, 32>(), a, b, length);
        }
        // fallback to AVX512
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

#endif

// Floating and Mixed Types
template <size_t N> struct IPImpl<N, float, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, float, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    };
};

template <size_t N> struct IPImpl<N, float, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    };
};

template <size_t N> struct IPImpl<N, float, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, Float16, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<16>{}, a, b, length);
    }
};
#endif

/////
///// Intel(R) AVX2 Implementations
/////

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
SVS_VALIDATE_BOOL_ENV(SVS_AVX2)
#if !SVS_AVX512_F && SVS_AVX2

template <> struct IPFloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    static constexpr size_t simd_width = 8;

    // Here, we can fill-in the shared init, accumulate, combine, and reduce methods.
    static __m256 init() { return _mm256_setzero_ps(); }

    static __m256 accumulate(__m256 accumulator, __m256 a, __m256 b) {
        return _mm256_fmadd_ps(a, b, accumulator);
    }

    static __m256 accumulate(mask_t /*m*/, __m256 accumulator, __m256 a, __m256 b) {
        // For AVX2, masking is handled in the load operations
        return _mm256_fmadd_ps(a, b, accumulator);
    }

    static __m256 combine(__m256 x, __m256 y) { return _mm256_add_ps(x, y); }
    static float reduce(__m256 x) { return simd::_mm256_reduce_add_ps(x); }
};

template <size_t N> struct IPImpl<N, float, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, float, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, float, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
    }
};

template <size_t N> struct IPImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
        return svs::simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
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
template <> struct IPFloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    using reg_t = svs::simd::float32x8_t;
    static constexpr size_t simd_width = 8;

    static reg_t init() { return simd::setzero_f32x8(); }

    static reg_t accumulate(reg_t accumulator, reg_t a, reg_t b) {
        return simd::fmadd_f32x8(a, b, accumulator);
    }

    static reg_t accumulate(mask_t /*m*/, reg_t accumulator, reg_t a, reg_t b) {
        // As for Intel(R) AVX2, masking is handled in the load operations: the inactive
        // lanes hold zero, so their product is already zero.
        return simd::fmadd_f32x8(a, b, accumulator);
    }

    static reg_t combine(reg_t x, reg_t y) { return simd::add_f32x8(x, y); }
    static float reduce(reg_t x) { return simd::reduce_add_f32x8(x); }
};

// Integer kernels, the counterpart of the Intel(R) AVX-512 VNNI ones.
template <std::integral To, size_t SIMDWidth> struct IPDotProdOp;

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

///
/// Inner product of 8-bit operands, accumulated in integers.
///
/// SDOT multiplies and sums four lanes per 32-bit accumulator lane with no intermediate
/// rounding, so the result is exact and equals the Intel(R) AVX-512 VNNI kernel's, which
/// is likewise exact. The 32-bit accumulator is the bound: each term is at most 128 * 128,
/// so wrapping needs more than about 131000 elements, far above every extent in
/// `supported_dim_list`.
///
template <>
struct IPDotProdOp<int8_t, 16> : public svs::simd::ConvertForDotProd<int8_t, 16> {
    using parent = svs::simd::ConvertForDotProd<int8_t, 16>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;
    using accum_t = int32x4_t;

    SVS_FORCE_INLINE static accum_t init() { return vdupq_n_s32(0); }

    SVS_FORCE_INLINE static accum_t accumulate(accum_t accumulator, reg_t a, reg_t b) {
        return vdotq_s32(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t
    accumulate(mask_t /*m*/, accum_t accumulator, reg_t a, reg_t b) {
        // The loads zero the inactive lanes, whose product is then zero.
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t combine(accum_t x, accum_t y) {
        return vaddq_s32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(accum_t x) {
        return lib::narrow_cast<float>(vaddvq_s32(x));
    }
};

/// As `IPDotProdOp<int8_t, 16>`, with UDOT and an unsigned accumulator. Each term is at
/// most 255 * 255, so wrapping needs more than about 66000 elements.
template <>
struct IPDotProdOp<uint8_t, 16> : public svs::simd::ConvertForDotProd<uint8_t, 16> {
    using parent = svs::simd::ConvertForDotProd<uint8_t, 16>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;
    using accum_t = uint32x4_t;

    SVS_FORCE_INLINE static accum_t init() { return vdupq_n_u32(0); }

    SVS_FORCE_INLINE static accum_t accumulate(accum_t accumulator, reg_t a, reg_t b) {
        return vdotq_u32(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t
    accumulate(mask_t /*m*/, accum_t accumulator, reg_t a, reg_t b) {
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t combine(accum_t x, accum_t y) {
        return vaddq_u32(x, y);
    }

    SVS_FORCE_INLINE static float reduce(accum_t x) {
        return lib::narrow_cast<float>(vaddvq_u32(x));
    }
};

// Selects the op for one element-type pair at the dot-product level; see the matching
// overload set in svs/core/distance/euclidean.h for why this is an overload set.
template <size_t N>
SVS_FORCE_INLINE float
ip_neon_dotprod(const int8_t* a, const int8_t* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(IPDotProdOp<int8_t, 16>{}, a, b, length);
}

template <size_t N>
SVS_FORCE_INLINE float
ip_neon_dotprod(const uint8_t* a, const uint8_t* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(IPDotProdOp<uint8_t, 16>{}, a, b, length);
}

template <typename Ea, typename Eb, size_t N>
SVS_FORCE_INLINE float
ip_neon_dotprod(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);
}

#endif

// Binary16 kernels for FEAT_FHM, the counterpart of nothing on x86: there the conversion
// is one instruction per eight lanes, so converting first costs little.
template <size_t Bits, size_t SIMDWidth> struct IPFhmOp;

SVS_VALIDATE_BOOL_ENV(SVS_NEON_FHM)
#if SVS_NEON_FHM

///
/// Inner product of binary16 operands, multiplied straight into a binary32 accumulator.
///
/// Returns what `IPFloatOp<8>` returns, bit for bit; svs/core/distance/simd_utils_neon.h
/// records why, and why it is worth the separate kernel.
///
template <> struct IPFhmOp<16, 8> : public svs::simd::ConvertForFhm<16, 8> {
    using parent = svs::simd::ConvertForFhm<16, 8>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;
    using accum_t = svs::simd::float32x8_t;

    SVS_FORCE_INLINE static accum_t init() { return simd::setzero_f32x8(); }

    SVS_FORCE_INLINE static accum_t accumulate(accum_t accumulator, reg_t a, reg_t b) {
        return simd::fmlal_f16x8(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t
    accumulate(mask_t /*m*/, accum_t accumulator, reg_t a, reg_t b) {
        // The loads zero the inactive lanes, whose product is then zero.
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static accum_t combine(accum_t x, accum_t y) {
        return simd::add_f32x8(x, y);
    }

    SVS_FORCE_INLINE static float reduce(accum_t x) { return simd::reduce_add_f32x8(x); }
};

// Selects the op for one element-type pair at the FEAT_FHM level. Only the pair with
// binary16 on both sides gains anything: FMLAL needs both multiplicands in half precision,
// so a mixed pair still converts. Everything else is what the dot-product level does, that
// level's instructions being available here too.
template <size_t N>
SVS_FORCE_INLINE float
ip_neon_fhm(const Float16* a, const Float16* b, lib::MaybeStatic<N> length) {
    return simd::generic_simd_op(IPFhmOp<16, 8>{}, a, b, length);
}

template <typename Ea, typename Eb, size_t N>
SVS_FORCE_INLINE float
ip_neon_fhm(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {
    return ip_neon_dotprod(a, b, length);
}

#endif

#include "svs/multi-arch/arm/preprocessor.h"

// One kernel per element-type pair at each Arm ISA level; see the matching block in
// svs/core/distance/euclidean.h.
#define SVS_IP_NEON_KERNEL(Ea, Eb, ...)                                    \
    template <size_t N> struct IPImpl<N, Ea, Eb, AVX_AVAILABILITY::NEON> { \
        SVS_NOINLINE static float                                          \
        compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {    \
            return simd::generic_simd_op(IPFloatOp<8>{}, a, b, length);    \
        }                                                                  \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_IP_NEON_KERNEL)
#undef SVS_IP_NEON_KERNEL

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

#define SVS_IP_NEON_DOTPROD_KERNEL(Ea, Eb, ...)                                    \
    template <size_t N> struct IPImpl<N, Ea, Eb, AVX_AVAILABILITY::NEON_DOTPROD> { \
        SVS_NOINLINE static float                                                  \
        compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {            \
            return ip_neon_dotprod(a, b, length);                                  \
        }                                                                          \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_IP_NEON_DOTPROD_KERNEL)
#undef SVS_IP_NEON_DOTPROD_KERNEL

#endif

SVS_VALIDATE_BOOL_ENV(SVS_NEON_FHM)
#if SVS_NEON_FHM

#define SVS_IP_NEON_FHM_KERNEL(Ea, Eb, ...)                                       \
    template <size_t N> struct IPImpl<N, Ea, Eb, AVX_AVAILABILITY::NEON_FHM> {     \
        SVS_NOINLINE static float                                                  \
        compute(const Ea* a, const Eb* b, lib::MaybeStatic<N> length) {            \
            return ip_neon_fhm(a, b, length);                                      \
        }                                                                          \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_IP_NEON_FHM_KERNEL)
#undef SVS_IP_NEON_FHM_KERNEL

#endif

#endif

SVS_VALIDATE_BOOL_ENV(SVS_TARGET_X86_64)
SVS_VALIDATE_BOOL_ENV(SVS_TARGET_AARCH64)
#if SVS_TARGET_X86_64

#include "svs/core/distance/dispatch_surface.h" // generated by cmake configure
#include "svs/multi-arch/x86/preprocessor.h"

// Declare MIP kernels for all supported <dim, avx_level> combinations
#define SVS_IP_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_IP(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_IP_EXTERN)
#undef SVS_IP_EXTERN

#elif SVS_TARGET_AARCH64

#include "svs/core/distance/dispatch_surface_arm.h" // generated by cmake configure
#include "svs/multi-arch/arm/preprocessor.h"

// Declare MIP kernels for all supported <dim, isa_level> combinations
#define SVS_IP_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_IP(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_IP_EXTERN)
#undef SVS_IP_EXTERN

#endif

} // namespace svs::distance
