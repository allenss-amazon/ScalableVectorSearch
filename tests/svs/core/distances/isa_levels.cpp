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

// Every ISA level has to compute what the scalar fallback computes, for every element-type
// pair and every vector length, or the level the dispatch chain happens to select changes
// the answer. The per-distance test files cover the level this host selects; this one walks
// the levels explicitly, so a host that supports several checks all of them and a kernel
// reachable only on weaker hardware is not left untested here.
//
// Levels are taken from `SVS_FOR_EACH_RUNTIME_ISA`, the same list the entry points
// dispatch through, and each is entered only when its runtime predicate holds -- a kernel
// built for an extension this CPU lacks would fault, not merely disagree.

// headers under test
#include "svs/core/distance/cosine.h"
#include "svs/core/distance/euclidean.h"
#include "svs/core/distance/inner_product.h"

#include "svs/lib/avx_detection.h"
#include "svs/lib/float16.h"
#include "svs/lib/static.h"

// catch2
#include "catch2/catch_approx.hpp"
#include "catch2/catch_test_macros.hpp"

// tests
#include "tests/utils/generators.h"
#include "tests/utils/utils.h"

#include <cmath>
#include <cstdint>
#include <type_traits>
#include <vector>

namespace {

using svs::distance::AVX_AVAILABILITY;

// Lengths chosen around the structure of `generic_simd_op`: below one register, exactly
// one, a partial unrolled block, an exact unrolled block, and one past each boundary, for
// both the 8-lane floating-point ops and the 16-lane integer ones. The 64-element step is
// a full unrolled block at the widest op.
constexpr std::array<size_t, 15> dynamic_lengths{
    1, 7, 8, 9, 15, 16, 17, 31, 32, 33, 63, 64, 65, 223, 768};

// Element-type pairs reach a level's kernels through `svs::distance::AVX_AVAILABILITY`, so
// the comparison is made against the kernel at `NONE` -- `generic_l2` and friends -- rather
// than against a separate reference implementation: that is the fallback a host with no
// usable level would compute, and the one the per-distance test files already check
// against a double-precision reference.
//
// The tolerance is relative and the same for every pair, because the reference is the
// bound on it. The scalar kernel accumulates in `float` whatever the element type, so over
// 768 elements of 8-bit data its own total is already off by a few parts in 10^5; a level
// that accumulates exactly in integers differs from it by that much, in the level's favour.
// What the exactness of those kernels buys is asserted separately below, against an exact
// reference.
constexpr double relative_tolerance = 1e-4;

// Inner product and cosine similarity sum signed terms, so a random pair of vectors is
// close to orthogonal and the total is far smaller than the terms that produced it. The
// rounding error is set by those terms, not by what they cancel to, so a relative bound on
// the total is not a bound on the error -- it tightens without limit as the cancellation
// gets better. `Catch::Approx` accepts a value within *either* its epsilon or its margin,
// so the two are given together: the relative check is what normally applies, and this
// absolute one takes over once the total has cancelled below it.
//
// The margin is `relative_tolerance` times the sum of the absolute terms, which is the
// quantity a summation's error is actually proportional to. Squared Euclidean distance
// sums non-negative terms and cannot cancel, so for it the two bounds coincide.
template <typename Ea, typename Eb>
double absolute_margin(const std::vector<Ea>& a, const std::vector<Eb>& b) {
    double accum = 0;
    for (size_t i = 0; i < a.size(); ++i) {
        accum += std::abs(svs_test::promote(a[i])) * std::abs(svs_test::promote(b[i]));
    }
    return relative_tolerance * accum;
}

// The range each element type is generated over: its full range for the 8-bit types, and
// the unit interval for the floating-point ones, as the per-distance test files use. Each
// side is generated independently, so a mixed pair draws each from its own range instead of
// from an intersection that would exclude most of one type's values.
template <typename E> constexpr std::pair<double, double> bounds() {
    if constexpr (std::is_same_v<E, uint8_t>) {
        return {0, 255};
    } else if constexpr (std::is_same_v<E, int8_t>) {
        return {-128, 127};
    } else {
        return {-1, 1};
    }
}

// `a_norm` as the cosine entry point receives it: the norm of the left-hand argument,
// computed once by the caller.
template <typename Ea> float left_norm(const std::vector<Ea>& a) {
    double accum = 0;
    for (const auto& x : a) {
        accum += svs_test::promote(x) * svs_test::promote(x);
    }
    return static_cast<float>(std::sqrt(accum));
}

///
/// Replaces subnormal binary16 elements with the smallest normal one.
///
/// `Float16`'s conversion to `float` flushes subnormals to zero -- its
/// `float16_to_float_untyped_slow` says as much, "without norm/denorm (it makes code
/// slow)" -- while every SIMD converter is IEEE-correct: FCVTL here, `_mm256_cvtph_ps` and
/// `_mm512_cvtph_ps` on x86. On such an element the scalar kernel is the inaccurate side,
/// so comparing a level against it says nothing about the level. The per-distance test
/// files never notice because their vectors are long enough that one dropped element of
/// magnitude below 2^-14 is far under the tolerance; the short lengths below are where it
/// shows. The converters' agreement is asserted directly instead, in
/// tests/svs/core/distances/simd_utils.cpp.
///
template <typename E> void replace_subnormal_halves(std::vector<E>& v) {
    if constexpr (std::is_same_v<E, svs::Float16>) {
        constexpr uint16_t exponent_mask = 0x7C00;
        constexpr uint16_t significand_mask = 0x03FF;
        constexpr uint16_t smallest_normal = 0x0400;
        for (auto& x : v) {
            if ((x.raw() & exponent_mask) == 0 && (x.raw() & significand_mask) != 0) {
                x = svs::Float16::from_raw(smallest_normal);
            }
        }
    }
}

// Fills `a` and `b` with `length` random elements, each side over its own range.
template <typename Ea, typename Eb>
void populate_pair(std::vector<Ea>& a, std::vector<Eb>& b, size_t length) {
    constexpr auto bounds_a = bounds<Ea>();
    constexpr auto bounds_b = bounds<Eb>();
    auto generator_a = svs_test::make_generator<Ea>(bounds_a.first, bounds_a.second);
    auto generator_b = svs_test::make_generator<Eb>(bounds_b.first, bounds_b.second);
    svs_test::populate(a, generator_a, length);
    svs_test::populate(b, generator_b, length);
    replace_subnormal_halves(a);
    replace_subnormal_halves(b);
}

template <AVX_AVAILABILITY Level, size_t N, typename Ea, typename Eb>
void compare_against_fallback(size_t length) {
    auto a = std::vector<Ea>{};
    auto b = std::vector<Eb>{};
    populate_pair(a, b, length);

    auto extent = svs::lib::MaybeStatic<N>(length);
    const auto* pa = a.data();
    const auto* pb = b.data();
    constexpr double tol = relative_tolerance;

    auto l2_expected =
        svs::distance::L2Impl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(pa, pb, extent);
    CATCH_REQUIRE(
        svs::distance::L2Impl<N, Ea, Eb, Level>::compute(pa, pb, extent) ==
        Catch::Approx(l2_expected).epsilon(tol)
    );

    auto margin = absolute_margin(a, b);
    auto ip_expected =
        svs::distance::IPImpl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(pa, pb, extent);
    CATCH_REQUIRE(
        svs::distance::IPImpl<N, Ea, Eb, Level>::compute(pa, pb, extent) ==
        Catch::Approx(ip_expected).epsilon(tol).margin(margin)
    );

    // Cosine similarity divides by the two norms, so a zero-norm argument would make both
    // sides NaN and the comparison meaningless. Random 8-bit data can produce one for a
    // short vector, so that case is skipped rather than asserted on.
    auto a_norm = left_norm(a);
    double b_norm_square = 0;
    for (const auto& x : b) {
        b_norm_square += svs_test::promote(x) * svs_test::promote(x);
    }
    if (a_norm > 0 && b_norm_square > 0) {
        auto cosine_expected =
            svs::distance::CosineSimilarityImpl<N, Ea, Eb, AVX_AVAILABILITY::NONE>::compute(
                pa, pb, a_norm, extent
            );
        // The kernel divides the inner product by the two norms, so the margin on it
        // divides through as well.
        CATCH_REQUIRE(
            svs::distance::CosineSimilarityImpl<N, Ea, Eb, Level>::compute(
                pa, pb, a_norm, extent
            ) == Catch::Approx(cosine_expected)
                     .epsilon(tol)
                     .margin(margin / (a_norm * std::sqrt(b_norm_square)))
        );
    }
}

// One fixed extent from `supported_dim_list` whose kernels the library compiles ahead of
// time, plus the dynamic-extent kernels over every length above. 100 is the fixed extent
// with a ragged tail at both op widths, so it exercises the masked epilogue of the
// ahead-of-time kernels too.
template <AVX_AVAILABILITY Level, typename Ea, typename Eb> void compare_all_extents() {
    compare_against_fallback<Level, 100, Ea, Eb>(100);
    compare_against_fallback<Level, 128, Ea, Eb>(128);
    for (auto length : dynamic_lengths) {
        compare_against_fallback<Level, svs::Dynamic, Ea, Eb>(length);
    }
}

#define SVS_COMPARE_ONE_PAIR(Ea, Eb, LEVEL) compare_all_extents<LEVEL, Ea, Eb>();

template <AVX_AVAILABILITY Level> void compare_all_type_pairs();

#define SVS_COMPARE_ONE_LEVEL(LEVEL, SUPPORTED)                               \
    template <> void compare_all_type_pairs<AVX_AVAILABILITY::LEVEL>() {      \
        SVS_FOR_EACH_TYPE_PAIR(SVS_COMPARE_ONE_PAIR, AVX_AVAILABILITY::LEVEL) \
    }
SVS_FOR_EACH_RUNTIME_ISA(SVS_COMPARE_ONE_LEVEL)
#undef SVS_COMPARE_ONE_LEVEL

///
/// The levels whose 8-bit kernels accumulate in integers instead of converting to `float`,
/// each with the runtime predicate that makes those kernels reachable.
///
/// Such a kernel sums exactly and rounds once, at the final conversion of the total to
/// `float`, so its result is `static_cast<float>` of the exact integer total -- a stronger
/// statement than the tolerance above, and the one that makes the Arm and x86 integer
/// kernels return the same value for the same input despite their different instructions.
///
/// On x86 this is the Intel(R) AVX-512 level, whose 8-bit kernels take the VNNI path only
/// where the CPU reports VNNI and convert to `float` otherwise, which is why the predicate
/// here is VNNI rather than AVX-512 foundation.
///
SVS_VALIDATE_BOOL_ENV(SVS_TARGET_AARCH64)
SVS_VALIDATE_BOOL_ENV(SVS_TARGET_X86_64)
#if SVS_TARGET_AARCH64
#define SVS_FOR_EACH_EXACT_INTEGER_LEVEL(M)        \
    M(NEON_DOTPROD, is_neon_dotprod_supported)     \
    M(NEON_FHM, is_neon_fhm_supported)
#elif SVS_TARGET_X86_64
#define SVS_FOR_EACH_EXACT_INTEGER_LEVEL(M) M(AVX512, is_avx512vnni_supported)
#else
// No level on this target has integer kernels.
#define SVS_FOR_EACH_EXACT_INTEGER_LEVEL(M) /* end */
#endif

// The exact totals, computed in a width wide enough that no term can overflow it.
template <typename Ea, typename Eb> struct ExactTotals {
    int64_t l2{0};
    int64_t ip{0};
    int64_t norm_b{0};

    ExactTotals(const std::vector<Ea>& a, const std::vector<Eb>& b) {
        for (size_t i = 0; i < a.size(); ++i) {
            auto x = static_cast<int64_t>(a[i]);
            auto y = static_cast<int64_t>(b[i]);
            l2 += (x - y) * (x - y);
            ip += x * y;
            norm_b += y * y;
        }
    }
};

template <AVX_AVAILABILITY Level, size_t N, typename E> void check_exact(size_t length) {
    auto a = std::vector<E>{};
    auto b = std::vector<E>{};
    populate_pair(a, b, length);
    auto exact = ExactTotals<E, E>(a, b);

    auto extent = svs::lib::MaybeStatic<N>(length);
    const auto* pa = a.data();
    const auto* pb = b.data();

    CATCH_REQUIRE(
        svs::distance::L2Impl<N, E, E, Level>::compute(pa, pb, extent) ==
        static_cast<float>(exact.l2)
    );
    CATCH_REQUIRE(
        svs::distance::IPImpl<N, E, E, Level>::compute(pa, pb, extent) ==
        static_cast<float>(exact.ip)
    );

    // The same arithmetic the kernel performs on its totals: both are converted once, and
    // the division and square root are the only other operations.
    auto a_norm = left_norm(a);
    if (a_norm > 0 && exact.norm_b > 0) {
        auto expected = static_cast<float>(exact.ip) /
                        (std::sqrt(static_cast<float>(exact.norm_b)) * a_norm);
        CATCH_REQUIRE(
            svs::distance::CosineSimilarityImpl<N, E, E, Level>::compute(
                pa, pb, a_norm, extent
            ) == expected
        );
    }
}

template <AVX_AVAILABILITY Level> void check_exact_all() {
    check_exact<Level, 100, int8_t>(100);
    check_exact<Level, 100, uint8_t>(100);
    check_exact<Level, 128, int8_t>(128);
    check_exact<Level, 128, uint8_t>(128);
    for (auto length : dynamic_lengths) {
        check_exact<Level, svs::Dynamic, int8_t>(length);
        check_exact<Level, svs::Dynamic, uint8_t>(length);
    }
}

} // namespace

CATCH_TEST_CASE("ISA levels agree with the scalar fallback", "[core][distance][simd]") {
    // A target with no SIMD level expands to nothing here; the scalar kernels it would use
    // are the subject of the per-distance test files.
#define SVS_SECTION_ONE_LEVEL(LEVEL, SUPPORTED)                                      \
    if (svs::detail::avx_runtime_flags.SUPPORTED()) {                                \
        CATCH_SECTION(#LEVEL) { compare_all_type_pairs<AVX_AVAILABILITY::LEVEL>(); } \
    }
    SVS_FOR_EACH_RUNTIME_ISA(SVS_SECTION_ONE_LEVEL)
#undef SVS_SECTION_ONE_LEVEL

    // Reached on a target whose dispatch chain is empty, where the loop above expands to
    // nothing and there is otherwise no assertion in this test case.
    CATCH_REQUIRE(svs::distance::supported_dim_list.size() > 1);
}

CATCH_TEST_CASE("Integer kernels are exact", "[core][distance][simd]") {
#define SVS_SECTION_ONE_EXACT_LEVEL(LEVEL, SUPPORTED)                         \
    if (svs::detail::avx_runtime_flags.SUPPORTED()) {                         \
        CATCH_SECTION(#LEVEL) { check_exact_all<AVX_AVAILABILITY::LEVEL>(); } \
    }
    SVS_FOR_EACH_EXACT_INTEGER_LEVEL(SVS_SECTION_ONE_EXACT_LEVEL)
#undef SVS_SECTION_ONE_EXACT_LEVEL

    // Reached where no level on this target has integer kernels, or where this CPU does
    // not support the one that does.
    CATCH_REQUIRE(svs::distance::supported_dim_list.size() > 1);
}
