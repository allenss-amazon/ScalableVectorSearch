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

// Three questions about the shape of the Arm kernels, each one a thing that looked worth
// changing until it was measured. Fixed at 128 dimensions and a cache-resident working set:
// these are diagnostics for deciding how to write a kernel, not a benchmark of the library.
// kernel_bench in the parent directory measures the library.
//
//   1. How many independent accumulator chains does the kernel want? `generic_simd_op`
//      unrolls by four over an eight-lane op, which is eight independent 128-bit chains.
//      A core with more SIMD pipes might want more.
//
//   2. What does the lane-order reduction cost? It is what makes the kernels agree with
//      the Intel(R) AVX2 ones bit for bit, and it is slower than a pairwise FADDV.
//
//   3. For binary16, is FMLAL faster than converting first, and does it give the same
//      answer? FEAT_FHM is enabled for that one function, so the file builds at the
//      baseline and runs anywhere; the section is skipped unless the CPU reports the
//      feature.
//
// The SVE vector length is printed too, when built with SVE: on a core whose SVE registers
// are 128 bits -- Neoverse-V2 among them -- SVE offers no width over NEON, which settles
// whether a predicated rewrite could be faster before anyone writes one.

#include <cstdio>

#if !defined(__aarch64__)

int main() {
    std::printf("arm_kernel_shape: AArch64 only; this host is not AArch64.\n");
    return 0;
}

#else

#include <algorithm>
#include <arm_neon.h>
#include <chrono>
#include <cstdint>
#include <cstring>
#include <random>
#include <utility>
#include <vector>

#include <asm/hwcap.h>
#include <sys/auxv.h>

#if defined(__ARM_FEATURE_SVE)
#include <arm_sve.h>
#endif

namespace {

constexpr size_t dims = 128;
constexpr size_t vectors = 1024;
constexpr size_t repeats = 4000;

// Eight lanes of float, as two halves, matching the library's layout.
struct f32x8 {
    float32x4_t lo;
    float32x4_t hi;
};

inline f32x8 load_f32(const float* p) { return {vld1q_f32(p), vld1q_f32(p + 4)}; }

// Lane order, as `simd::_mm256_reduce_add_ps` sums.
inline float reduce_lane_order(f32x8 x) {
    float lanes[8];
    vst1q_f32(lanes, x.lo);
    vst1q_f32(lanes + 4, x.hi);
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum += lanes[i];
    }
    return sum;
}

// Pairwise, via FADDV: fewer instructions and a shorter dependency chain, and a different
// result, which is why the library does not use it.
inline float reduce_pairwise(f32x8 x) { return vaddvq_f32(vaddq_f32(x.lo, x.hi)); }

// Squared L2 over `Chains` independent eight-lane accumulators.
template <size_t Chains, bool LaneOrder>
__attribute__((noinline)) float l2(const float* a, const float* b) {
    f32x8 acc[Chains];
    for (auto& v : acc) {
        v = {vdupq_n_f32(0), vdupq_n_f32(0)};
    }
    constexpr size_t step = 8 * Chains;
    for (size_t i = 0; i + step <= dims; i += step) {
        for (size_t u = 0; u < Chains; ++u) {
            auto av = load_f32(a + i + 8 * u);
            auto bv = load_f32(b + i + 8 * u);
            auto cl = vsubq_f32(av.lo, bv.lo);
            auto ch = vsubq_f32(av.hi, bv.hi);
            acc[u].lo = vfmaq_f32(acc[u].lo, cl, cl);
            acc[u].hi = vfmaq_f32(acc[u].hi, ch, ch);
        }
    }
    // Pairwise tree over the accumulators, as `generic_simd_op` combines them.
    for (size_t width = Chains / 2; width >= 1; width /= 2) {
        for (size_t u = 0; u < width; ++u) {
            acc[u].lo = vaddq_f32(acc[u].lo, acc[u + width].lo);
            acc[u].hi = vaddq_f32(acc[u].hi, acc[u + width].hi);
        }
        if (width == 1) {
            break;
        }
    }
    return LaneOrder ? reduce_lane_order(acc[0]) : reduce_pairwise(acc[0]);
}

// Binary16 inner product, converting to binary32 first: what the portable kernel does.
__attribute__((noinline)) float ip_f16_convert(const uint16_t* a, const uint16_t* b) {
    f32x8 acc[4];
    for (auto& v : acc) {
        v = {vdupq_n_f32(0), vdupq_n_f32(0)};
    }
    for (size_t i = 0; i + 32 <= dims; i += 32) {
        for (size_t u = 0; u < 4; ++u) {
            auto ha = vreinterpretq_f16_u16(vld1q_u16(a + i + 8 * u));
            auto hb = vreinterpretq_f16_u16(vld1q_u16(b + i + 8 * u));
            acc[u].lo = vfmaq_f32(
                acc[u].lo, vcvt_f32_f16(vget_low_f16(ha)), vcvt_f32_f16(vget_low_f16(hb))
            );
            acc[u].hi = vfmaq_f32(acc[u].hi, vcvt_high_f32_f16(ha), vcvt_high_f32_f16(hb));
        }
    }
    auto x = f32x8{vaddq_f32(acc[0].lo, acc[1].lo), vaddq_f32(acc[0].hi, acc[1].hi)};
    auto y = f32x8{vaddq_f32(acc[2].lo, acc[3].lo), vaddq_f32(acc[2].hi, acc[3].hi)};
    return reduce_lane_order({vaddq_f32(x.lo, y.lo), vaddq_f32(x.hi, y.hi)});
}

// The same, with FMLAL/FMLAL2: no conversion, and the product of two binary16 values still
// fits binary32 exactly, so the result is unchanged.
//
// FEAT_FHM is enabled for this function alone, not for the translation unit. Given the
// feature for the whole file, the compiler also fuses the convert-then-FMA above into FMLAL
// -- that being exactly the operation FMLAL performs -- and then the comparison is FMLAL
// against itself, and the unguarded function faults on a CPU without the feature.
#pragma GCC push_options
#pragma GCC target("arch=armv8.2-a+fp16fml")
#define SVS_ANALYSIS_HAVE_FMLAL 1
__attribute__((noinline)) float ip_f16_fmlal(const uint16_t* a, const uint16_t* b) {
    f32x8 acc[4];
    for (auto& v : acc) {
        v = {vdupq_n_f32(0), vdupq_n_f32(0)};
    }
    for (size_t i = 0; i + 32 <= dims; i += 32) {
        for (size_t u = 0; u < 4; ++u) {
            auto ha = vreinterpretq_f16_u16(vld1q_u16(a + i + 8 * u));
            auto hb = vreinterpretq_f16_u16(vld1q_u16(b + i + 8 * u));
            acc[u].lo = vfmlalq_low_f16(acc[u].lo, ha, hb);
            acc[u].hi = vfmlalq_high_f16(acc[u].hi, ha, hb);
        }
    }
    auto x = f32x8{vaddq_f32(acc[0].lo, acc[1].lo), vaddq_f32(acc[0].hi, acc[1].hi)};
    auto y = f32x8{vaddq_f32(acc[2].lo, acc[3].lo), vaddq_f32(acc[2].hi, acc[3].hi)};
    return reduce_lane_order({vaddq_f32(x.lo, y.lo), vaddq_f32(x.hi, y.hi)});
}
#pragma GCC pop_options

template <typename T, typename Kernel>
std::pair<double, float> run(Kernel&& kernel, const T* query, const T* data) {
    float checksum = 0;
    auto start = std::chrono::steady_clock::now();
    for (size_t r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < vectors; ++i) {
            checksum += kernel(query, data + i * dims);
        }
    }
    auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return {static_cast<double>(repeats * vectors) / elapsed / 1e6, checksum};
}

} // namespace

int main() {
#if defined(__ARM_FEATURE_SVE)
    std::printf(
        "SVE vector length: %llu bits (%llu float lanes). No width over NEON when 128.\n\n",
        static_cast<unsigned long long>(svcntb()) * 8,
        static_cast<unsigned long long>(svcntw())
    );
#else
    std::printf("SVE: not enabled at compile time (build with +sve to report its width)\n\n"
    );
#endif

    std::mt19937 rng(3);
    std::uniform_real_distribution<float> dist(-1, 1);
    std::vector<float> query(dims);
    std::vector<float> data(dims * vectors);
    for (auto& x : query) {
        x = dist(rng);
    }
    for (auto& x : data) {
        x = dist(rng);
    }

    std::printf("-- squared L2, independent eight-lane accumulator chains --\n");
    auto [r2, c2] =
        run([](const float* a, const float* b) { return l2<2, true>(a, b); },
            query.data(),
            data.data());
    auto [r4, c4] =
        run([](const float* a, const float* b) { return l2<4, true>(a, b); },
            query.data(),
            data.data());
    auto [r8, c8] =
        run([](const float* a, const float* b) { return l2<8, true>(a, b); },
            query.data(),
            data.data());
    std::printf("2 chains            : %6.1f Mdist/s  checksum=%.9g\n", r2, c2);
    std::printf("4 chains (shipped)  : %6.1f Mdist/s  checksum=%.9g\n", r4, c4);
    std::printf("8 chains            : %6.1f Mdist/s  checksum=%.9g\n", r8, c8);
    std::printf("8 / 4               : %.2fx\n", r8 / r4);

    std::printf("\n-- squared L2, final reduction --\n");
    auto [rlane, clane] =
        run([](const float* a, const float* b) { return l2<4, true>(a, b); },
            query.data(),
            data.data());
    auto [rpair, cpair] =
        run([](const float* a, const float* b) { return l2<4, false>(a, b); },
            query.data(),
            data.data());
    std::printf("lane order (shipped): %6.1f Mdist/s  checksum=%.9g\n", rlane, clane);
    std::printf("pairwise FADDV      : %6.1f Mdist/s  checksum=%.9g\n", rpair, cpair);
    std::printf(
        "cost of lane order  : %.1f%%  (buys bit-identity with the Intel(R) AVX2 "
        "kernels)\n",
        rpair > 0 ? 100.0 * (rpair - rlane) / rpair : 0.0
    );

    // Binary16 operands built from the same values, so the two paths are comparable.
    std::vector<uint16_t> query_h(dims);
    std::vector<uint16_t> data_h(dims * vectors);
    auto to_half = [](float value) {
        __fp16 half = static_cast<__fp16>(value);
        uint16_t bits;
        std::memcpy(&bits, &half, sizeof(bits));
        return bits;
    };
    for (size_t i = 0; i < dims; ++i) {
        query_h[i] = to_half(query[i]);
    }
    for (size_t i = 0; i < dims * vectors; ++i) {
        data_h[i] = to_half(data[i]);
    }

    std::printf("\n-- inner product, binary16 --\n");
    auto [rconv, cconv] = run(ip_f16_convert, query_h.data(), data_h.data());
    std::printf("convert then FMA    : %6.1f Mdist/s  checksum=%.9g\n", rconv, cconv);
#if defined(SVS_ANALYSIS_HAVE_FMLAL)
    // Compiled in is not the same as runnable: `+fp16fml` only tells the compiler it may
    // emit FMLAL. On a CPU without FEAT_FHM the instruction is absent and executing it
    // faults, so the capability is checked before the section runs.
    if ((::getauxval(AT_HWCAP) & HWCAP_ASIMDFHM) != 0) {
        auto [rfml, cfml] = run(ip_f16_fmlal, query_h.data(), data_h.data());
        std::printf("FMLAL               : %6.1f Mdist/s  checksum=%.9g\n", rfml, cfml);
        std::printf(
            "FMLAL / convert     : %.2fx   bit-identical: %s\n",
            rfml / rconv,
            std::memcmp(&cconv, &cfml, sizeof(cconv)) == 0 ? "yes" : "NO"
        );
    } else {
        std::printf(
            "FMLAL               : compiled in, but this CPU does not report FEAT_FHM, "
            "so it is not run\n"
        );
    }
#else
    std::printf("FMLAL               : not available in this compiler\n");
#endif
    return 0;
}

#endif // __aarch64__
