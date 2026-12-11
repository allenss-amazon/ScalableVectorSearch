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

#pragma once

#include <dlfcn.h>

#ifdef __aarch64__
#include <asm/hwcap.h>
#include <sys/auxv.h>
#endif

namespace svs::detail {

// Every query below is answered on every target, including the ones whose feature cannot
// exist there. The dispatch chain in svs/core/distance/distance_core.h asks about each ISA
// level in the surface for the target it was compiled for, and a level is reachable only
// when its query answers true, so a target without the feature answers false rather than
// omitting the member.
#ifdef __x86_64__
struct AVXRuntimeFlags {
    AVXRuntimeFlags() {
        unsigned int eax, ebx, ecx, edx;

        __asm__ __volatile__("cpuid" : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx) : "a"(0));

        bool extended_features = eax >= 7;

        __asm__ __volatile__("cpuid"
                             : "=a"(eax), "=b"(ebx), "=c"(ecx), "=d"(edx)
                             : "a"(7), "c"(0));

        avx2 = extended_features && ((ebx & (1 << 5)) != 0);
        avx512f = extended_features && ((ebx & (1 << 16)) != 0);
        avx512vnni = extended_features && ((ecx & (1 << 11)) != 0);
    }

    bool is_avx2_supported() const noexcept { return avx2; }
    bool is_avx512f_supported() const noexcept { return avx512f; }
    bool is_avx512vnni_supported() const noexcept { return avx512vnni; }

    bool is_neon_supported() const noexcept { return false; }
    bool is_neon_dotprod_supported() const noexcept { return false; }
    bool is_neon_fhm_supported() const noexcept { return false; }

    bool avx2;
    bool avx512f;
    bool avx512vnni;
};
#elif defined(__aarch64__)
struct AVXRuntimeFlags {
    // AArch64 has no unprivileged equivalent of CPUID: the ID_AA64* registers trap at EL0
    // unless the kernel opts into emulating them. AT_HWCAP is the kernel's own answer and
    // needs no such opt-in, so it is read instead.
    AVXRuntimeFlags() {
        unsigned long hwcap = ::getauxval(AT_HWCAP);
        neon = (hwcap & HWCAP_ASIMD) != 0;
        neon_dotprod = (hwcap & HWCAP_ASIMDDP) != 0;
        neon_fhm = (hwcap & HWCAP_ASIMDFHM) != 0;
    }

    bool is_avx2_supported() const noexcept { return false; }
    bool is_avx512f_supported() const noexcept { return false; }
    bool is_avx512vnni_supported() const noexcept { return false; }

    bool is_neon_supported() const noexcept { return neon; }
    bool is_neon_dotprod_supported() const noexcept { return neon_dotprod; }

    // The NEON_FHM level is a superset of NEON_DOTPROD: its 8-bit kernels are the
    // dot-product ones, and only its binary16 kernels differ. The query therefore answers
    // for the whole level rather than for the one feature the level is named after, so a
    // CPU with FEAT_FHM but not FEAT_DotProd is routed to a level it can actually run.
    bool is_neon_fhm_supported() const noexcept { return neon_fhm && neon_dotprod; }

    // Advanced SIMD. Mandatory in the AArch64 base ABI, so this is true on every CPU that
    // can run this build; it is still queried rather than assumed because the kernel may
    // mask the capability, and because the NEON level is reachable only through the same
    // predicate every other level uses.
    bool neon;
    // FEAT_DotProd: SDOT/UDOT, the 8-bit integer dot product used by the NEON_DOTPROD
    // kernels. Optional in Armv8.2-A, mandatory from Armv8.4-A.
    bool neon_dotprod;
    // FEAT_FHM: FMLAL/FMLAL2, which multiply binary16 operands straight into a binary32
    // accumulator. Optional from Armv8.2-A. Present on Neoverse-V1 and -V2, absent on
    // Neoverse-N1.
    bool neon_fhm;
};
#else
struct AVXRuntimeFlags {
    bool is_avx2_supported() const noexcept { return false; }
    bool is_avx512f_supported() const noexcept { return false; }
    bool is_avx512vnni_supported() const noexcept { return false; }
    bool is_neon_supported() const noexcept { return false; }
    bool is_neon_dotprod_supported() const noexcept { return false; }
    bool is_neon_fhm_supported() const noexcept { return false; }
};
#endif

inline const AVXRuntimeFlags avx_runtime_flags = {};

} // namespace svs::detail
