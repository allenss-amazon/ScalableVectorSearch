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

#include <cstdint>
#include <type_traits>

#include "catch2/catch_test_macros.hpp"

#include "svs/core/distance/simd_utils.h"
#include "svs/lib/preprocessor.h"
#include "svs/lib/static.h"

// The mask representation and `create_mask` are shared by every target; only the mapping
// onto an intrinsic mask type is target-specific, so that part is asserted separately
// below.
CATCH_TEST_CASE("Mask representation", "[distance][simd]") {
    CATCH_REQUIRE(std::is_same_v<svs::mask_repr_t<2>, uint8_t>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_repr_t<4>, uint8_t>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_repr_t<8>, uint8_t>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_repr_t<16>, uint16_t>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_repr_t<32>, uint32_t>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_repr_t<64>, uint64_t>);

    CATCH_REQUIRE(svs::no_mask<2>() == 0xFF);
    CATCH_REQUIRE(svs::no_mask<4>() == 0xFF);
    CATCH_REQUIRE(svs::no_mask<8>() == 0xFF);
    CATCH_REQUIRE(svs::no_mask<16>() == 0xFFFF);
    CATCH_REQUIRE(svs::no_mask<32>() == 0xFFFFFFFF);
    CATCH_REQUIRE(svs::no_mask<64>() == 0xFFFFFFFFFFFFFFFF);

    CATCH_REQUIRE(svs::create_mask<2>(svs::lib::MaybeStatic<5>()) == 0x1);
    CATCH_REQUIRE(svs::create_mask<32>(svs::lib::MaybeStatic<100>()) == 0xF);
    CATCH_REQUIRE(svs::create_mask<32>(svs::lib::MaybeStatic(100)) == 0xF);
    CATCH_REQUIRE(svs::create_mask<16>(svs::lib::MaybeStatic<100>()) == 0xF);
    CATCH_REQUIRE(svs::create_mask<16>(svs::lib::MaybeStatic<16>()) == 0xFFFF);

    // The masked loads take the number of live elements to be the mask's population
    // count, so the live bits have to be the low ones and contiguous.
    CATCH_REQUIRE(__builtin_popcount(svs::create_mask<8>(svs::lib::MaybeStatic(11))) == 3);
    CATCH_REQUIRE(
        __builtin_popcount(svs::create_mask<16>(svs::lib::MaybeStatic(100))) == 4
    );
    CATCH_REQUIRE(__builtin_popcount(svs::create_mask<8>(svs::lib::MaybeStatic(16))) == 8);
}

SVS_VALIDATE_BOOL_ENV(SVS_TARGET_AARCH64)
#if SVS_TARGET_AARCH64

#include <array>
#include <cmath>
#include <numeric>

// The AArch64 kernels are built on these, and their arithmetic agreement with the
// Intel(R) AVX2 kernels rests on each one matching its `__m256` counterpart lane for lane.
CATCH_TEST_CASE("Advanced SIMD eight-lane operations", "[distance][simd]") {
    namespace simd = svs::simd;

    auto lanes = [](simd::float32x8_t v) {
        auto out = std::array<float, 8>{};
        vst1q_f32(out.data(), v.lo);
        vst1q_f32(out.data() + 4, v.hi);
        return out;
    };

    CATCH_SECTION("Zero initialization") {
        CATCH_REQUIRE(lanes(simd::setzero_f32x8()) == std::array<float, 8>{});
    }

    CATCH_SECTION("Loads assign lanes in memory order") {
        // `lo` holds the first four elements and `hi` the next four, which is where
        // `_mm256_loadu_ps` puts them.
        auto source = std::array<float, 8>{1, 2, 3, 4, 5, 6, 7, 8};
        CATCH_REQUIRE(lanes(svs::simd::ConvertToFloat<8>::load(source.data())) == source);
    }

    CATCH_SECTION("Arithmetic is lane-wise") {
        auto x = std::array<float, 8>{1, 2, 3, 4, 5, 6, 7, 8};
        auto y = std::array<float, 8>{8, 7, 6, 5, 4, 3, 2, 1};
        auto a = svs::simd::ConvertToFloat<8>::load(x.data());
        auto b = svs::simd::ConvertToFloat<8>::load(y.data());

        CATCH_REQUIRE(
            lanes(simd::add_f32x8(a, b)) == std::array<float, 8>{9, 9, 9, 9, 9, 9, 9, 9}
        );
        CATCH_REQUIRE(
            lanes(simd::sub_f32x8(a, b)) == std::array<float, 8>{-7, -5, -3, -1, 1, 3, 5, 7}
        );
        CATCH_REQUIRE(
            lanes(simd::fmadd_f32x8(a, b, b)) ==
            std::array<float, 8>{16, 21, 24, 25, 24, 21, 16, 9}
        );
    }

    CATCH_SECTION("Multiply-add is fused") {
        // FMLA rounds once, as FMA does, and that is what makes the kernels agree with
        // their `_mm256_fmadd_ps` counterparts. (1 + 2^-12)^2 is the witness: it needs 25
        // significand bits, so rounding the product before the addend is subtracted loses
        // the low one, and rounding only the sum keeps it.
        constexpr float root = 1.0F + 0x1p-12F;
        auto squared = std::array<float, 8>{};
        squared.fill(root);
        auto minus_one = std::array<float, 8>{};
        minus_one.fill(-1.0F);

        auto operand = svs::simd::ConvertToFloat<8>::load(squared.data());
        auto fused = lanes(simd::fmadd_f32x8(
            operand, operand, svs::simd::ConvertToFloat<8>::load(minus_one.data())
        ));
        CATCH_REQUIRE(fused[0] == std::fma(root, root, -1.0F));
        CATCH_REQUIRE(fused[0] != root * root - 1.0F);
    }

    CATCH_SECTION("Reduction sums in lane order") {
        // `simd::_mm256_reduce_add_ps` adds lane 0 through lane 7 in order. Summing a
        // large value against seven small ones is the case where the order is visible:
        // any other grouping gives a different float.
        auto values = std::array<float, 8>{
            1.0F, 0x1p-24F, 0x1p-24F, 0x1p-24F, 0x1p-24F, 0x1p-24F, 0x1p-24F, 0x1p-24F};
        auto expected =
            std::accumulate(values.begin(), values.end(), 0.0F, std::plus<float>());
        CATCH_REQUIRE(
            simd::reduce_add_f32x8(svs::simd::ConvertToFloat<8>::load(values.data())) ==
            expected
        );
    }

    CATCH_SECTION("Conversions are exact for every element type") {
        // Each 8-bit integer and each binary16 value is representable in binary32, so a
        // converted operand is identical to the one the x86 kernels convert.
        auto unsigned_bytes = std::array<uint8_t, 8>{0, 1, 127, 128, 200, 255, 42, 99};
        CATCH_REQUIRE(
            lanes(svs::simd::ConvertToFloat<8>::load(unsigned_bytes.data())) ==
            std::array<float, 8>{0, 1, 127, 128, 200, 255, 42, 99}
        );

        auto signed_bytes = std::array<int8_t, 8>{0, -1, 127, -128, -100, 55, -7, 9};
        CATCH_REQUIRE(
            lanes(svs::simd::ConvertToFloat<8>::load(signed_bytes.data())) ==
            std::array<float, 8>{0, -1, 127, -128, -100, 55, -7, 9}
        );

        // 1, -1, the largest finite value, the smallest normal, -5, pi to binary16, zero,
        // and the smallest subnormal. FCVTL is IEEE-correct for all of them, which is also
        // what `_mm256_cvtph_ps` gives, so the expected values are written out rather than
        // taken from `Float16`'s own conversion: that one documents itself as skipping
        // subnormals (`// without norm/denorm`) and returns zero for the last entry.
        auto halves = std::array<svs::Float16, 8>{
            svs::Float16::from_raw(0x3C00),
            svs::Float16::from_raw(0xBC00),
            svs::Float16::from_raw(0x7BFF),
            svs::Float16::from_raw(0x0400),
            svs::Float16::from_raw(0xC500),
            svs::Float16::from_raw(0x4248),
            svs::Float16::from_raw(0x0000),
            svs::Float16::from_raw(0x0001)};
        CATCH_REQUIRE(
            lanes(svs::simd::ConvertToFloat<8>::load(halves.data())) ==
            std::array<float, 8>{
                1.0F, -1.0F, 65504.0F, 0x1p-14F, -5.0F, 3.140625F, 0.0F, 0x1p-24F}
        );

        // Every normal binary16 value, which is the range `Float16` does convert, comes
        // back from FCVTL as `Float16` converts it.
        for (uint32_t raw = 0x0400; raw < 0x7C00; ++raw) {
            auto normals = std::array<svs::Float16, 8>{};
            normals.fill(svs::Float16::from_raw(static_cast<uint16_t>(raw)));
            auto converted = lanes(svs::simd::ConvertToFloat<8>::load(normals.data()));
            CATCH_REQUIRE(converted[0] == static_cast<float>(normals[0]));
        }
    }

    CATCH_SECTION("Masked loads zero the inactive lanes") {
        // The ragged epilogue reads fewer than eight elements; the rest must come back as
        // zero so that they contribute nothing, which is what the x86 masked loads do.
        auto source = std::array<float, 8>{1, 2, 3, 4, 5, 6, 7, 8};
        auto mask = svs::create_mask<8>(svs::lib::MaybeStatic(11));
        CATCH_REQUIRE(
            lanes(svs::simd::ConvertToFloat<8>::load(mask, source.data())) ==
            std::array<float, 8>{1, 2, 3, 0, 0, 0, 0, 0}
        );

        auto bytes = std::array<uint8_t, 8>{9, 8, 7, 6, 5, 4, 3, 2};
        CATCH_REQUIRE(
            lanes(svs::simd::ConvertToFloat<8>::load(mask, bytes.data())) ==
            std::array<float, 8>{9, 8, 7, 0, 0, 0, 0, 0}
        );
    }
}

#endif

SVS_VALIDATE_BOOL_ENV(SVS_TARGET_X86)
#if SVS_TARGET_X86

#include "x86intrin.h"

CATCH_TEST_CASE("Masks", "[distance]") {
    // Make sure aliases are working
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_t<uint8_t>, __mmask8>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_t<uint16_t>, __mmask16>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_t<uint32_t>, __mmask32>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_t<uint64_t>, __mmask64>);

    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_from_length_t<2>, __mmask8>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_from_length_t<4>, __mmask8>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_from_length_t<8>, __mmask8>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_from_length_t<16>, __mmask16>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_from_length_t<32>, __mmask32>);
    CATCH_REQUIRE(std::is_same_v<svs::mask_intrinsic_from_length_t<64>, __mmask64>);
}

#endif
