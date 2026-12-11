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
#include "svs/lib/saveload.h"
#include "svs/lib/static.h"

// stl
#include <cassert>
#include <cmath>
#include <functional>
#include <iostream>
#include <memory>
#include <type_traits>

namespace svs::distance {
// Forward declare implementation to allow entry point to be near the top.
template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx>
struct CosineSimilarityImpl;

// Generic Entry Point
// Call as one of either:
// ```
// (1) CosineSimilarity::compute(a, b, length)
// (2) CosineSimilarity::compute<length>(a, b)
// ```
// Where (2) is when length is known at compile time and (1) is when length is not.
class CosineSimilarity {
  public:
    template <typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, float a_norm, size_t N) {
        // A level without a kernel for this type pair resolves to the scalar fallback, so
        // the chain is the same whether or not the level covers the pair.
#define SVS_CS_TRY_LEVEL(LEVEL, SUPPORTED)                                              \
    if (__builtin_expect(svs::detail::avx_runtime_flags.SUPPORTED(), 1)) {              \
        return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute( \
            a, b, a_norm, lib::MaybeStatic(N)                                           \
        );                                                                              \
    }
        SVS_FOR_EACH_RUNTIME_ISA(SVS_CS_TRY_LEVEL)
#undef SVS_CS_TRY_LEVEL
        return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, a_norm, lib::MaybeStatic(N)
        );
    }

    template <size_t N, typename Ea, typename Eb>
    static constexpr float compute(const Ea* a, const Eb* b, float a_norm) {
        // An extent outside `supported_dim_list` has no ahead-of-time kernel, so it is
        // routed to the dynamic-extent one rather than instantiated here.
#define SVS_CS_TRY_LEVEL(LEVEL, SUPPORTED)                                            \
    if (__builtin_expect(svs::detail::avx_runtime_flags.SUPPORTED(), 1)) {            \
        if constexpr (is_dim_supported<N>()) {                                        \
            return CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::LEVEL>::compute( \
                a, b, a_norm, lib::MaybeStatic<N>()                                   \
            );                                                                        \
        } else {                                                                      \
            return CosineSimilarityImpl<Dynamic, Ea, Eb, AVX_AVAILABILITY::LEVEL>::   \
                compute(a, b, a_norm, lib::MaybeStatic(N));                           \
        }                                                                             \
    }
        SVS_FOR_EACH_RUNTIME_ISA(SVS_CS_TRY_LEVEL)
#undef SVS_CS_TRY_LEVEL
        return CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
            a, b, a_norm, lib::MaybeStatic<N>()
        );
    }
};

///
/// @brief Functor for computing Cosine Similarity.
///
/// This is the primary functor for implementing the Cosine similarity between
/// two vectors in R^n. This functor uses the externally defined
/// \ref compute_distancecosine "compute" method and is thus capable of being extended
/// externally.
///
struct DistanceCosineSimilarity {
  public:
    /// Vectors are more similar if their similarity is greater.
    using compare = std::greater<>;

    /// Fix-argument is required.
    static constexpr bool must_fix_argument = true;

    ///
    /// This functor uses ``fix_argument`` to compute the norm of the left-hand argument.
    /// As such, it is stateful and not implicitly broadcastable.
    ///
    static const bool implicit_broadcast = false;

    /// @brief Compute and store the norm of ``x``
    template <typename T, size_t Extent> void fix_argument(const std::span<T, Extent>& x) {
        norm_ = norm(x);
    }

    ///// Members
    // Norm of the current query.
    float norm_;

    // IO
    static constexpr std::string_view name = "cosine_similarity";

    lib::SaveTable save() const { return DistanceSerialization::save(name); }

    static bool
    check_load_compatibility(std::string_view schema, svs::lib::Version version) {
        return DistanceSerialization::check_load_compatibility(schema, version);
    }

    DistanceCosineSimilarity static load(const lib::ContextFreeLoadTable& table) {
        // Throws if check fails.
        DistanceSerialization::check_load(table, name);
        return DistanceCosineSimilarity();
    }
};

inline constexpr bool operator==(DistanceCosineSimilarity, DistanceCosineSimilarity) {
    return true;
}

///
/// @ingroup distance_overload
/// @anchor compute_distancecosine
/// @brief Compute the Cosine similarity between two vectors in R^n.
///
/// @tparam Ea The element type for each component of the left-hand argument.
/// @tparam Eb The element type for each component of the right-hand argument.
/// @tparam Da The compile-time length of left-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
/// @tparam Db The compile-time length of right-hand argument. May be ``svs::Dynamic`` if
///     this is to be discovered during runtime.
///
/// @param distance The cosine similarity distance functor. Must have had ``fix_argument``
///     called previously with left-hand argument ``a``.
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
float compute(DistanceCosineSimilarity distance, std::span<Ea, Da> a, std::span<Eb, Db> b) {
    assert(a.size() == b.size());
    constexpr size_t extent = lib::extract_extent(Da, Db);
    if constexpr (extent == Dynamic) {
        return CosineSimilarity::compute(a.data(), b.data(), distance.norm_, a.size());
    } else {
        return CosineSimilarity::compute<extent>(a.data(), b.data(), distance.norm_);
    }
}

/////
///// Generic Implementation
/////

template <size_t N, typename Ea, typename Eb>
float generic_cosine_similarity(
    const Ea* a,
    const Eb* b,
    float a_norm,
    lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
) {
    float result = 0;
    float accum = 0;
    for (size_t i = 0; i < length.size(); ++i) {
        float bi_float = static_cast<float>(b[i]);
        accum += bi_float * bi_float;
        result += static_cast<float>(a[i]) * bi_float;
    }
    return result / (a_norm * std::sqrt(accum));
};

template <size_t N, typename Ea, typename Eb, AVX_AVAILABILITY Avx>
struct CosineSimilarityImpl {
    SVS_NOINLINE static float compute(
        const Ea* a,
        const Eb* b,
        float a_norm,
        lib::MaybeStatic<N> length = lib::MaybeStatic<N>()
    ) {
        return generic_cosine_similarity(a, b, a_norm, length);
    }
};

/////
///// Intel(R) AVX-512 Implementations
/////

// Shared implementation among those that use floating-point arithmetic.
template <size_t SIMDWidth> struct CosineFloatOp;

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
#if SVS_AVX512_F

template <> struct CosineFloatOp<16> : public svs::simd::ConvertToFloat<16> {
    using parent = svs::simd::ConvertToFloat<16>;
    using mask_t = typename parent::mask_t;

    // A lightweight struct to contain both the partial results for the inner product
    // of the left-hand and right-hand as well as partial results for computing the norm
    // of the right-hand.
    struct Pair {
        __m512 op;
        __m512 norm;
    };

    static Pair init() { return {_mm512_setzero_ps(), _mm512_setzero_ps()}; };

    static Pair accumulate(Pair accumulator, __m512 a, __m512 b) {
        return {
            _mm512_fmadd_ps(a, b, accumulator.op), _mm512_fmadd_ps(b, b, accumulator.norm)};
    }

    static Pair accumulate(mask_t m, Pair accumulator, __m512 a, __m512 b) {
        return {
            _mm512_mask3_fmadd_ps(a, b, accumulator.op, m),
            _mm512_mask3_fmadd_ps(b, b, accumulator.norm, m)};
    }

    static Pair combine(Pair x, Pair y) {
        return {_mm512_add_ps(x.op, y.op), _mm512_add_ps(x.norm, y.norm)};
    }

    static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(_mm512_reduce_add_ps(x.op), _mm512_reduce_add_ps(x.norm));
    }
};

// Small Integers
SVS_VALIDATE_BOOL_ENV(SVS_AVX512_VNNI)
#if SVS_AVX512_VNNI
template <size_t N>
struct CosineSimilarityImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        if (__builtin_expect(svs::detail::avx_runtime_flags.is_avx512vnni_supported(), 1)) {
            auto sum = _mm512_setzero_epi32();
            auto bnorm_accum = _mm512_setzero_epi32();
            auto mask = create_mask<32>(length);
            auto all = no_mask<32>();

            for (size_t j = 0; j < length.size(); j += 32) {
                auto temp_a =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, a + j);
                auto va = _mm512_cvtepi8_epi16(temp_a);

                auto temp_b =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, b + j);
                auto vb = _mm512_cvtepi8_epi16(temp_b);

                bnorm_accum = _mm512_dpwssd_epi32(bnorm_accum, vb, vb);
                sum = _mm512_dpwssd_epi32(sum, va, vb);
            }

            float b_norm =
                std::sqrt(static_cast<float>(_mm512_reduce_add_epi32(bnorm_accum)));
            return lib::narrow_cast<float>(_mm512_reduce_add_epi32(sum)) /
                   (a_norm * b_norm);
        }
        // Fallback to AVX512
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        if (__builtin_expect(svs::detail::avx_runtime_flags.is_avx512vnni_supported(), 1)) {
            auto sum = _mm512_setzero_epi32();
            auto bnorm_accum = _mm512_setzero_epi32();
            auto mask = create_mask<32>(length);
            auto all = no_mask<32>();

            for (size_t j = 0; j < length.size(); j += 32) {
                auto temp_a =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, a + j);
                auto va = _mm512_cvtepu8_epi16(temp_a);

                auto temp_b =
                    _mm256_maskz_loadu_epi8(islast<32>(length, j) ? mask : all, b + j);
                auto vb = _mm512_cvtepu8_epi16(temp_b);

                bnorm_accum = _mm512_dpwssd_epi32(bnorm_accum, vb, vb);
                sum = _mm512_dpwssd_epi32(sum, va, vb);
            }
            float b_norm =
                std::sqrt(static_cast<float>(_mm512_reduce_add_epi32(bnorm_accum)));
            return lib::narrow_cast<float>(_mm512_reduce_add_epi32(sum)) /
                   (a_norm * b_norm);
        }
        // Fallback to AVX512
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

#endif

// Floating and Mixed Types
template <size_t N> struct CosineSimilarityImpl<N, float, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, float, uint8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N>
struct CosineSimilarityImpl<N, float, int8_t, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N>
struct CosineSimilarityImpl<N, float, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, Float16, float, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX512> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<16>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

#endif

/////
///// Intel(R) AVX2 Implementations
/////

SVS_VALIDATE_BOOL_ENV(SVS_AVX512_F)
SVS_VALIDATE_BOOL_ENV(SVS_AVX2)
#if !SVS_AVX512_F && SVS_AVX2

template <> struct CosineFloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    static constexpr size_t simd_width = 8;

    // A lightweight struct to contain both the partial results for the inner product
    // of the left-hand and right-hand as well as partial results for computing the norm
    // of the right-hand.
    struct Pair {
        __m256 op;
        __m256 norm;
    };

    static Pair init() { return {_mm256_setzero_ps(), _mm256_setzero_ps()}; };

    static Pair accumulate(Pair accumulator, __m256 a, __m256 b) {
        return {
            _mm256_fmadd_ps(a, b, accumulator.op), _mm256_fmadd_ps(b, b, accumulator.norm)};
    }

    static Pair accumulate(mask_t /*m*/, Pair accumulator, __m256 a, __m256 b) {
        // For AVX2, masking is handled in the load operations
        return {
            _mm256_fmadd_ps(a, b, accumulator.op), _mm256_fmadd_ps(b, b, accumulator.norm)};
    }

    static Pair combine(Pair x, Pair y) {
        return {_mm256_add_ps(x.op, y.op), _mm256_add_ps(x.norm, y.norm)};
    }

    static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(
            simd::_mm256_reduce_add_ps(x.op), simd::_mm256_reduce_add_ps(x.norm)
        );
    }
};

// Floating and Mixed Types
template <size_t N> struct CosineSimilarityImpl<N, float, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N> struct CosineSimilarityImpl<N, float, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N> struct CosineSimilarityImpl<N, float, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>(), a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    };
};

template <size_t N> struct CosineSimilarityImpl<N, float, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const float* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N> struct CosineSimilarityImpl<N, Float16, float, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const float* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, Float16, Float16, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const Float16* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N> struct CosineSimilarityImpl<N, int8_t, int8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const int8_t* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
    }
};

template <size_t N>
struct CosineSimilarityImpl<N, uint8_t, uint8_t, AVX_AVAILABILITY::AVX2> {
    SVS_NOINLINE static float
    compute(const uint8_t* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length) {
        auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
        return sum / (std::sqrt(norm) * a_norm);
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
template <> struct CosineFloatOp<8> : public svs::simd::ConvertToFloat<8> {
    using parent = svs::simd::ConvertToFloat<8>;
    using mask_t = typename parent::mask_t;
    using reg_t = svs::simd::float32x8_t;
    static constexpr size_t simd_width = 8;

    // A lightweight struct to contain both the partial results for the inner product
    // of the left-hand and right-hand as well as partial results for computing the norm
    // of the right-hand.
    struct Pair {
        reg_t op;
        reg_t norm;
    };

    static Pair init() { return {simd::setzero_f32x8(), simd::setzero_f32x8()}; };

    static Pair accumulate(Pair accumulator, reg_t a, reg_t b) {
        return {
            simd::fmadd_f32x8(a, b, accumulator.op),
            simd::fmadd_f32x8(b, b, accumulator.norm)};
    }

    static Pair accumulate(mask_t /*m*/, Pair accumulator, reg_t a, reg_t b) {
        // As for Intel(R) AVX2, masking is handled in the load operations: the inactive
        // lanes hold zero, so they contribute nothing to either partial result.
        return accumulate(accumulator, a, b);
    }

    static Pair combine(Pair x, Pair y) {
        return {simd::add_f32x8(x.op, y.op), simd::add_f32x8(x.norm, y.norm)};
    }

    static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(simd::reduce_add_f32x8(x.op), simd::reduce_add_f32x8(x.norm));
    }
};

// Integer kernels, the counterpart of the Intel(R) AVX-512 VNNI ones.
template <std::integral To, size_t SIMDWidth> struct CosineDotProdOp;

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

///
/// Cosine similarity of 8-bit operands: the inner product and the right-hand norm both
/// accumulated in integers, as the Intel(R) AVX-512 VNNI kernel does, with the single
/// floating-point division applied to the exact integer totals. The accumulator bounds
/// are those recorded on `IPDotProdOp` in svs/core/distance/inner_product.h; the norm's
/// terms are the smaller of the two sums, so the inner product's bound governs.
///
template <>
struct CosineDotProdOp<int8_t, 16> : public svs::simd::ConvertForDotProd<int8_t, 16> {
    using parent = svs::simd::ConvertForDotProd<int8_t, 16>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;

    // Partial results for the inner product of the two arguments and for the norm of the
    // right-hand one, which cosine similarity needs alongside it.
    struct Pair {
        int32x4_t op;
        int32x4_t norm;
    };

    SVS_FORCE_INLINE static Pair init() {
        auto zero = vdupq_n_s32(0);
        return {zero, zero};
    }

    SVS_FORCE_INLINE static Pair accumulate(Pair accumulator, reg_t a, reg_t b) {
        return {vdotq_s32(accumulator.op, a, b), vdotq_s32(accumulator.norm, b, b)};
    }

    SVS_FORCE_INLINE static Pair
    accumulate(mask_t /*m*/, Pair accumulator, reg_t a, reg_t b) {
        // The loads zero the inactive lanes, whose products are then zero.
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static Pair combine(Pair x, Pair y) {
        return {vaddq_s32(x.op, y.op), vaddq_s32(x.norm, y.norm)};
    }

    SVS_FORCE_INLINE static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(
            lib::narrow_cast<float>(vaddvq_s32(x.op)),
            lib::narrow_cast<float>(vaddvq_s32(x.norm))
        );
    }
};

/// As `CosineDotProdOp<int8_t, 16>`, with UDOT and unsigned accumulators.
template <>
struct CosineDotProdOp<uint8_t, 16> : public svs::simd::ConvertForDotProd<uint8_t, 16> {
    using parent = svs::simd::ConvertForDotProd<uint8_t, 16>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;

    struct Pair {
        uint32x4_t op;
        uint32x4_t norm;
    };

    SVS_FORCE_INLINE static Pair init() {
        auto zero = vdupq_n_u32(0);
        return {zero, zero};
    }

    SVS_FORCE_INLINE static Pair accumulate(Pair accumulator, reg_t a, reg_t b) {
        return {vdotq_u32(accumulator.op, a, b), vdotq_u32(accumulator.norm, b, b)};
    }

    SVS_FORCE_INLINE static Pair
    accumulate(mask_t /*m*/, Pair accumulator, reg_t a, reg_t b) {
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static Pair combine(Pair x, Pair y) {
        return {vaddq_u32(x.op, y.op), vaddq_u32(x.norm, y.norm)};
    }

    SVS_FORCE_INLINE static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(
            lib::narrow_cast<float>(vaddvq_u32(x.op)),
            lib::narrow_cast<float>(vaddvq_u32(x.norm))
        );
    }
};

// Selects the op for one element-type pair at the dot-product level; see the matching
// overload set in svs/core/distance/euclidean.h for why this is an overload set.
template <size_t N>
SVS_FORCE_INLINE float cosine_neon_dotprod(
    const int8_t* a, const int8_t* b, float a_norm, lib::MaybeStatic<N> length
) {
    auto [sum, norm] = simd::generic_simd_op(CosineDotProdOp<int8_t, 16>{}, a, b, length);
    return sum / (std::sqrt(norm) * a_norm);
}

template <size_t N>
SVS_FORCE_INLINE float cosine_neon_dotprod(
    const uint8_t* a, const uint8_t* b, float a_norm, lib::MaybeStatic<N> length
) {
    auto [sum, norm] = simd::generic_simd_op(CosineDotProdOp<uint8_t, 16>{}, a, b, length);
    return sum / (std::sqrt(norm) * a_norm);
}

template <typename Ea, typename Eb, size_t N>
SVS_FORCE_INLINE float
cosine_neon_dotprod(const Ea* a, const Eb* b, float a_norm, lib::MaybeStatic<N> length) {
    auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);
    return sum / (std::sqrt(norm) * a_norm);
}

#endif

// Binary16 kernels for FEAT_FHM.
template <size_t Bits, size_t SIMDWidth> struct CosineFhmOp;

SVS_VALIDATE_BOOL_ENV(SVS_NEON_FHM)
#if SVS_NEON_FHM

///
/// Cosine similarity of binary16 operands. Both partial results -- the inner product and
/// the norm of the right-hand argument -- are products of two binary16 values, so both go
/// through FMLAL. Returns what `CosineFloatOp<8>` returns, bit for bit.
///
template <> struct CosineFhmOp<16, 8> : public svs::simd::ConvertForFhm<16, 8> {
    using parent = svs::simd::ConvertForFhm<16, 8>;
    using reg_t = typename parent::reg_t;
    using mask_t = typename parent::mask_t;

    struct Pair {
        svs::simd::float32x8_t op;
        svs::simd::float32x8_t norm;
    };

    SVS_FORCE_INLINE static Pair init() {
        return {simd::setzero_f32x8(), simd::setzero_f32x8()};
    }

    SVS_FORCE_INLINE static Pair accumulate(Pair accumulator, reg_t a, reg_t b) {
        return {
            simd::fmlal_f16x8(accumulator.op, a, b),
            simd::fmlal_f16x8(accumulator.norm, b, b)};
    }

    SVS_FORCE_INLINE static Pair
    accumulate(mask_t /*m*/, Pair accumulator, reg_t a, reg_t b) {
        // The loads zero the inactive lanes, whose products are then zero.
        return accumulate(accumulator, a, b);
    }

    SVS_FORCE_INLINE static Pair combine(Pair x, Pair y) {
        return {simd::add_f32x8(x.op, y.op), simd::add_f32x8(x.norm, y.norm)};
    }

    SVS_FORCE_INLINE static std::pair<float, float> reduce(Pair x) {
        return std::make_pair(
            simd::reduce_add_f32x8(x.op), simd::reduce_add_f32x8(x.norm)
        );
    }
};

// Selects the op for one element-type pair at the FEAT_FHM level; see the matching overload
// set in svs/core/distance/inner_product.h.
template <size_t N>
SVS_FORCE_INLINE float cosine_neon_fhm(
    const Float16* a, const Float16* b, float a_norm, lib::MaybeStatic<N> length
) {
    auto [sum, norm] = simd::generic_simd_op(CosineFhmOp<16, 8>{}, a, b, length);
    return sum / (std::sqrt(norm) * a_norm);
}

template <typename Ea, typename Eb, size_t N>
SVS_FORCE_INLINE float cosine_neon_fhm(
    const Ea* a, const Eb* b, float a_norm, lib::MaybeStatic<N> length
) {
    return cosine_neon_dotprod(a, b, a_norm, length);
}

#endif

#include "svs/multi-arch/arm/preprocessor.h"

// One kernel per element-type pair at each Arm ISA level; see the matching block in
// svs/core/distance/euclidean.h.
#define SVS_CS_NEON_KERNEL(Ea, Eb, ...)                                                  \
    template <size_t N> struct CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::NEON> { \
        SVS_NOINLINE static float                                                        \
        compute(const Ea* a, const Eb* b, float a_norm, lib::MaybeStatic<N> length) {    \
            auto [sum, norm] = simd::generic_simd_op(CosineFloatOp<8>{}, a, b, length);  \
            return sum / (std::sqrt(norm) * a_norm);                                     \
        }                                                                                \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_CS_NEON_KERNEL)
#undef SVS_CS_NEON_KERNEL

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

#define SVS_CS_NEON_DOTPROD_KERNEL(Ea, Eb, ...)                                       \
    template <size_t N>                                                               \
    struct CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::NEON_DOTPROD> {          \
        SVS_NOINLINE static float                                                     \
        compute(const Ea* a, const Eb* b, float a_norm, lib::MaybeStatic<N> length) { \
            return cosine_neon_dotprod(a, b, a_norm, length);                         \
        }                                                                             \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_CS_NEON_DOTPROD_KERNEL)
#undef SVS_CS_NEON_DOTPROD_KERNEL

#endif

SVS_VALIDATE_BOOL_ENV(SVS_NEON_FHM)
#if SVS_NEON_FHM

#define SVS_CS_NEON_FHM_KERNEL(Ea, Eb, ...)                                       \
    template <size_t N>                                                           \
    struct CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::NEON_FHM> {           \
        SVS_NOINLINE static float compute(                                        \
            const Ea* a, const Eb* b, float a_norm, lib::MaybeStatic<N> length    \
        ) {                                                                       \
            return cosine_neon_fhm(a, b, a_norm, length);                         \
        }                                                                         \
    };
SVS_FOR_EACH_TYPE_PAIR(SVS_CS_NEON_FHM_KERNEL)
#undef SVS_CS_NEON_FHM_KERNEL

#endif

#endif

SVS_VALIDATE_BOOL_ENV(SVS_TARGET_X86_64)
SVS_VALIDATE_BOOL_ENV(SVS_TARGET_AARCH64)
#if SVS_TARGET_X86_64

#include "svs/core/distance/dispatch_surface.h" // generated by cmake configure
#include "svs/multi-arch/x86/preprocessor.h"

// Declare cosine similarity kernels for all supported <dim, avx_level> combinations
#define SVS_CS_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_CS(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_CS_EXTERN)
#undef SVS_CS_EXTERN

#elif SVS_TARGET_AARCH64

#include "svs/core/distance/dispatch_surface_arm.h" // generated by cmake configure
#include "svs/multi-arch/arm/preprocessor.h"

// Declare cosine similarity kernels for all supported <dim, isa_level> combinations
#define SVS_CS_EXTERN(DIM, LEVEL) SVS_INSTANTIATE_CS(extern template, DIM, LEVEL)
SVS_FOR_EACH_DISPATCH_TARGET(SVS_CS_EXTERN)
#undef SVS_CS_EXTERN

#endif
} // namespace svs::distance
