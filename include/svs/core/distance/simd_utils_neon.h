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

// Arm Advanced SIMD (NEON) loads and converters for the generic SIMD distance kernels.
//
// Included from svs/core/distance/simd_utils.h, which declares the templates this header
// specializes and defines the mask machinery and `generic_simd_op` it relies on. Including
// it directly would see neither.
//
// `simd_width` here is 8, not the 4 lanes of a NEON register, so that the arithmetic
// matches the Intel(R) AVX2 kernels lane for lane. The reason is correctness, not
// performance: floating-point addition is not associative, so the lane count fixes the
// result. An 8-lane operation built from two `float32x4_t` halves, a fused multiply-add
// per lane, and the same sequential reduction as `simd::_mm256_reduce_add_ps` returns the
// bit-identical value to the Intel(R) AVX2 kernel for every input, which is what lets the
// two be compared and lets one set of reference values test both.
//
// The width is not left at 8 for throughput reasons: these kernels are bound by L1 load
// bandwidth, not by the floating-point pipelines, and measuring 4, 8 and 16 independent
// accumulator chains on Neoverse-V2 -- which has four 128-bit SIMD pipes against
// Neoverse-N1's two -- found no gain past 4, so there is nothing to buy by widening.
//
// Every conversion below is exact -- each 8-bit integer and each IEEE binary16 value is
// representable in binary32 -- so the converted operands are identical to the x86 ones as
// well, and only the accumulation order could have differed.
//
// Exact means IEEE-correct, which for binary16 includes the subnormals. `Float16`'s own
// conversion to `float` does not: it flushes them to zero, as its
// `float16_to_float_untyped_slow` says. So on a subnormal element the kernels here agree
// with the x86 kernels and both differ from the scalar fallback, which is the inaccurate
// side. tests/svs/core/distances/simd_utils.cpp pins the converter's behaviour on those
// values.

#if !defined(__aarch64__)
#error "svs/core/distance/simd_utils_neon.h requires AArch64 (reached on another target)"
#endif

#include <arm_neon.h>

#include <array>
#include <cassert>
#include <cstddef>
#include <cstring>

#include "svs/lib/float16.h"
#include "svs/lib/preprocessor.h"

// Advanced SIMD is mandatory in the AArch64 base ABI, so a target that reaches this header
// without it -- a build with Advanced SIMD disabled, for instance -- cannot provide the
// kernels the dispatch surface declares. Say so here rather than at link time.
SVS_VALIDATE_BOOL_ENV(SVS_NEON)
static_assert(
    SVS_NEON == 1,
    "The AArch64 distance kernels need Advanced SIMD, which this build has disabled"
);

namespace svs::simd {

///
/// @brief Eight lanes of ``float``, held as the two halves of an Intel(R) AVX2 ``__m256``.
///
/// Lane ``i`` of ``lo`` is lane ``i`` of the x86 register and lane ``i`` of ``hi`` is lane
/// ``i + 4``, so a kernel written against this type reads memory in the same order and
/// combines the same lanes as its x86 counterpart.
///
struct float32x8_t {
    float32x4_t lo;
    float32x4_t hi;
};

/// @brief The all-lanes-zero value, matching ``_mm256_setzero_ps``.
SVS_FORCE_INLINE float32x8_t setzero_f32x8() {
    auto zero = vdupq_n_f32(0.0F);
    return {zero, zero};
}

/// @brief Lane-wise sum, matching ``_mm256_add_ps``.
SVS_FORCE_INLINE float32x8_t add_f32x8(float32x8_t x, float32x8_t y) {
    return {vaddq_f32(x.lo, y.lo), vaddq_f32(x.hi, y.hi)};
}

/// @brief Lane-wise difference, matching ``_mm256_sub_ps``.
SVS_FORCE_INLINE float32x8_t sub_f32x8(float32x8_t x, float32x8_t y) {
    return {vsubq_f32(x.lo, y.lo), vsubq_f32(x.hi, y.hi)};
}

/// @brief Lane-wise fused multiply-add ``a * b + c``, matching ``_mm256_fmadd_ps``.
///
/// FMLA rounds once, as FMA does, so a kernel built from this and `add_f32x8` rounds at
/// exactly the points the x86 kernel rounds at.
SVS_FORCE_INLINE float32x8_t fmadd_f32x8(float32x8_t a, float32x8_t b, float32x8_t c) {
    return {vfmaq_f32(c.lo, a.lo, b.lo), vfmaq_f32(c.hi, a.hi, b.hi)};
}

///
/// @brief Sum the eight lanes in lane order.
///
/// Deliberately sequential rather than a pairwise `vaddvq_f32`, which would be the faster
/// and slightly more accurate instruction: this reproduces the summation order of
/// `simd::_mm256_reduce_add_ps`, and with it the exact result of the Intel(R) AVX2
/// kernels. It runs once per distance computation, not once per element.
///
SVS_FORCE_INLINE float reduce_add_f32x8(float32x8_t x) {
    std::array<float, 8> lanes;
    vst1q_f32(lanes.data(), x.lo);
    vst1q_f32(lanes.data() + 4, x.hi);
    float sum{0};
    for (size_t i = 0; i < 8; ++i) {
        sum += lanes[i];
    }
    return sum;
}

namespace detail {

///
/// @brief Copy the leading ``count`` elements of ``src`` into a zeroed ``T[N]``.
///
/// The ragged epilogue of `generic_simd_op` reads fewer than a full register of elements.
/// Loading the full width would read past the end of the operand -- a fault, not merely a
/// garbage lane -- so the tail is staged through a zeroed buffer instead. The zeroed lanes
/// then contribute nothing: a zero difference squared and a zero product are both zero,
/// which is how the x86 kernels' masked loads behave.
///
template <typename T, size_t N>
SVS_FORCE_INLINE std::array<T, N> staged_tail(const T* src, size_t count) {
    assert(count <= N);
    auto buffer = std::array<T, N>{};
    std::memcpy(buffer.data(), src, count * sizeof(T));
    return buffer;
}

// `create_mask` sets the low `length % simd_width` bits, so the number of live elements is
// the mask's population count. Named rather than open-coded because every masked load
// below needs it.
SVS_FORCE_INLINE size_t live_lanes(uint32_t mask) {
    return static_cast<size_t>(__builtin_popcount(mask));
}

} // namespace detail

///
/// Loads for the floating-point kernels: eight lanes converted to ``float``, whatever the
/// stored element type. The counterpart of the Intel(R) AVX2 ``ConvertToFloat<8>``, with
/// the same lane assignment for each type.
///
template <> struct ConvertToFloat<8> {
    static constexpr size_t simd_width = 8;
    using mask_t = svs::mask_repr_t<simd_width>;

    // from float
    SVS_FORCE_INLINE static float32x8_t load(const float* ptr) {
        return {vld1q_f32(ptr), vld1q_f32(ptr + 4)};
    }

    SVS_FORCE_INLINE static float32x8_t load(mask_t m, const float* ptr) {
        auto buffer = detail::staged_tail<float, 8>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    // from float16
    //
    // Float16 wraps a `uint16_t`, so the eight halves are loaded as integers and
    // reinterpreted; FCVTL then widens each to binary32 exactly, as `_mm256_cvtph_ps`
    // does. The widening conversion is in the AArch64 base ISA and needs no feature test,
    // unlike the half-precision *arithmetic* of FEAT_FP16.
    //
    // The high half goes through `vcvt_high_f32_f16`, which is FCVTL2 on the register
    // already loaded, rather than `vcvt_f32_f16(vget_high_f16(...))`. The two compute the
    // same thing, but from the latter the compiler sees only the two 64-bit halves being
    // used and splits the load into a pair of 64-bit loads. These kernels are bound by L1
    // load bandwidth, not by the arithmetic, so spending two load slots per operand
    // instead of one costs about a third of the throughput on Float16 data.
    SVS_FORCE_INLINE static float32x8_t load(const Float16* ptr) {
        auto halves =
            vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(ptr)));
        return {vcvt_f32_f16(vget_low_f16(halves)), vcvt_high_f32_f16(halves)};
    }

    SVS_FORCE_INLINE static float32x8_t load(mask_t m, const Float16* ptr) {
        auto buffer = detail::staged_tail<Float16, 8>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    // from uint8
    SVS_FORCE_INLINE static float32x8_t load(const uint8_t* ptr) {
        auto widened = vmovl_u8(vld1_u8(ptr));
        return {
            vcvtq_f32_u32(vmovl_u16(vget_low_u16(widened))),
            vcvtq_f32_u32(vmovl_high_u16(widened))};
    }

    SVS_FORCE_INLINE static float32x8_t load(mask_t m, const uint8_t* ptr) {
        auto buffer = detail::staged_tail<uint8_t, 8>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    // from int8
    SVS_FORCE_INLINE static float32x8_t load(const int8_t* ptr) {
        auto widened = vmovl_s8(vld1_s8(ptr));
        return {
            vcvtq_f32_s32(vmovl_s16(vget_low_s16(widened))),
            vcvtq_f32_s32(vmovl_high_s16(widened))};
    }

    SVS_FORCE_INLINE static float32x8_t load(mask_t m, const int8_t* ptr) {
        auto buffer = detail::staged_tail<int8_t, 8>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    // Neither side is treated differently; both forward to the overloaded `load`.
    template <typename A> SVS_FORCE_INLINE static float32x8_t load_a(const A* a) {
        return load(a);
    }
    template <typename A> SVS_FORCE_INLINE static float32x8_t load_a(mask_t m, const A* a) {
        return load(m, a);
    }
    template <typename B> SVS_FORCE_INLINE static float32x8_t load_b(const B* b) {
        return load(b);
    }
    template <typename B> SVS_FORCE_INLINE static float32x8_t load_b(mask_t m, const B* b) {
        return load(m, b);
    }
};

SVS_VALIDATE_BOOL_ENV(SVS_NEON_DOTPROD)
#if SVS_NEON_DOTPROD

///
/// Loads for the ``int8_t`` dot-product kernels: sixteen 8-bit lanes, kept as integers.
///
/// SDOT consumes operands in this shape directly, so unlike the Intel(R) AVX-512 VNNI
/// path -- which widens to 16-bit lanes before DPWSSD -- nothing is converted here.
/// The accumulation is still exact, so both reach the same integer result.
///
template <> struct ConvertForDotProd<int8_t, 16> {
    static constexpr size_t simd_width = 16;
    using reg_t = int8x16_t;
    using mask_t = svs::mask_repr_t<simd_width>;

    SVS_FORCE_INLINE static reg_t load(const int8_t* ptr) { return vld1q_s8(ptr); }

    SVS_FORCE_INLINE static reg_t load(mask_t m, const int8_t* ptr) {
        auto buffer = detail::staged_tail<int8_t, 16>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    template <typename A> SVS_FORCE_INLINE static reg_t load_a(const A* a) {
        return load(a);
    }
    template <typename A> SVS_FORCE_INLINE static reg_t load_a(mask_t m, const A* a) {
        return load(m, a);
    }
    template <typename B> SVS_FORCE_INLINE static reg_t load_b(const B* b) {
        return load(b);
    }
    template <typename B> SVS_FORCE_INLINE static reg_t load_b(mask_t m, const B* b) {
        return load(m, b);
    }
};

///
/// Loads for the ``uint8_t`` dot-product kernels: sixteen 8-bit lanes for UDOT.
///
template <> struct ConvertForDotProd<uint8_t, 16> {
    static constexpr size_t simd_width = 16;
    using reg_t = uint8x16_t;
    using mask_t = svs::mask_repr_t<simd_width>;

    SVS_FORCE_INLINE static reg_t load(const uint8_t* ptr) { return vld1q_u8(ptr); }

    SVS_FORCE_INLINE static reg_t load(mask_t m, const uint8_t* ptr) {
        auto buffer = detail::staged_tail<uint8_t, 16>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    template <typename A> SVS_FORCE_INLINE static reg_t load_a(const A* a) {
        return load(a);
    }
    template <typename A> SVS_FORCE_INLINE static reg_t load_a(mask_t m, const A* a) {
        return load(m, a);
    }
    template <typename B> SVS_FORCE_INLINE static reg_t load_b(const B* b) {
        return load(b);
    }
    template <typename B> SVS_FORCE_INLINE static reg_t load_b(mask_t m, const B* b) {
        return load(m, b);
    }
};

#endif

SVS_VALIDATE_BOOL_ENV(SVS_NEON_FHM)
#if SVS_NEON_FHM

///
/// Loads for the binary16 kernels that use FEAT_FHM: eight halves, left unconverted.
///
/// FMLAL takes its multiplicands as binary16 and accumulates into binary32, so there is no
/// conversion step at all -- which is the whole point. Converting first costs two FCVTL per
/// eight lanes per operand, and in a 128-element kernel that is 64 conversions against 32
/// multiply-adds, so the conversions, not the arithmetic, set the rate.
///
/// The result is the same as the converted path's, bit for bit. Widening a binary16 value
/// to binary32 is exact, and the product of two of them needs at most 22 significand bits,
/// so binary32 holds it exactly either way; the single rounding happens on the addition in
/// both. `vfmlalq_low_f16` takes lanes 0-3 and `vfmlalq_high_f16` lanes 4-7, which is where
/// `ConvertToFloat<8>` puts them too, so the lanes correspond as well.
///
template <> struct ConvertForFhm<16, 8> {
    static constexpr size_t simd_width = 8;
    using reg_t = float16x8_t;
    using mask_t = svs::mask_repr_t<simd_width>;

    SVS_FORCE_INLINE static reg_t load(const Float16* ptr) {
        return vreinterpretq_f16_u16(vld1q_u16(reinterpret_cast<const uint16_t*>(ptr)));
    }

    SVS_FORCE_INLINE static reg_t load(mask_t m, const Float16* ptr) {
        auto buffer = detail::staged_tail<Float16, 8>(ptr, detail::live_lanes(m));
        return load(buffer.data());
    }

    template <typename A> SVS_FORCE_INLINE static reg_t load_a(const A* a) {
        return load(a);
    }
    template <typename A> SVS_FORCE_INLINE static reg_t load_a(mask_t m, const A* a) {
        return load(m, a);
    }
    template <typename B> SVS_FORCE_INLINE static reg_t load_b(const B* b) {
        return load(b);
    }
    template <typename B> SVS_FORCE_INLINE static reg_t load_b(mask_t m, const B* b) {
        return load(m, b);
    }
};

/// @brief Widening multiply-add of all eight halves into the two accumulator halves.
SVS_FORCE_INLINE float32x8_t
fmlal_f16x8(float32x8_t accumulator, float16x8_t a, float16x8_t b) {
    return {
        vfmlalq_low_f16(accumulator.lo, a, b), vfmlalq_high_f16(accumulator.hi, a, b)};
}

#endif

} // namespace svs::simd
