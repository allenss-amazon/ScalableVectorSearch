/*
 * Copyright 2025 Intel Corporation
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

// header under test
#include "svs/lib/avx_detection.h"

// catch2
#include "catch2/catch_test_macros.hpp"
#include <iostream>

CATCH_TEST_CASE("AVX detection", "[lib][lib-avx-detection]") {
    std::cout << "Checking AVX availability...\n";
    std::cout << "AVX2: " << std::boolalpha
              << svs::detail::avx_runtime_flags.is_avx2_supported() << "\n";
    std::cout << "AVX512F: " << std::boolalpha
              << svs::detail::avx_runtime_flags.is_avx512f_supported() << "\n";
    std::cout << "AVX512VNNI: " << std::boolalpha
              << svs::detail::avx_runtime_flags.is_avx512vnni_supported() << "\n";
    std::cout << "NEON: " << std::boolalpha
              << svs::detail::avx_runtime_flags.is_neon_supported() << "\n";
    std::cout << "NEON dot product: " << std::boolalpha
              << svs::detail::avx_runtime_flags.is_neon_dotprod_supported() << "\n";
    std::cout << "NEON FEAT_FHM: " << std::boolalpha
              << svs::detail::avx_runtime_flags.is_neon_fhm_supported() << "\n";

    // A level belonging to another target is never reported as available, so the dispatch
    // chain on this target can never select it.
#ifdef __x86_64__
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_supported() == false);
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_dotprod_supported() == false);
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_fhm_supported() == false);

    CATCH_SECTION("Patching") {
        auto& mutable_flags =
            const_cast<svs::detail::AVXRuntimeFlags&>(svs::detail::avx_runtime_flags);
        auto original = mutable_flags.avx512f;
        mutable_flags.avx512f = false;
        CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_avx512f_supported() == false);
        mutable_flags.avx512f = original;
    }
#endif

#ifdef __aarch64__
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_avx2_supported() == false);
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_avx512f_supported() == false);
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_avx512vnni_supported() == false);

    // Advanced SIMD is mandatory in the AArch64 base ABI, so a CPU running this build
    // always reports it.
    CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_supported());

    // FEAT_DotProd and FEAT_FHM are optional, so their kernels are reachable only where
    // they are present; what is asserted is that the chain cannot claim a level without the
    // levels beneath it, since each is built on the one below.
    if (svs::detail::avx_runtime_flags.is_neon_dotprod_supported()) {
        CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_supported());
    }
    if (svs::detail::avx_runtime_flags.is_neon_fhm_supported()) {
        CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_dotprod_supported());
        CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_supported());
    }

    CATCH_SECTION("Patching") {
        auto& mutable_flags =
            const_cast<svs::detail::AVXRuntimeFlags&>(svs::detail::avx_runtime_flags);
        auto original = mutable_flags.neon_dotprod;
        mutable_flags.neon_dotprod = false;
        CATCH_REQUIRE(svs::detail::avx_runtime_flags.is_neon_dotprod_supported() == false);
        mutable_flags.neon_dotprod = original;
    }
#endif
}
