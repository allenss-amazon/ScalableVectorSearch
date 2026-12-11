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

// What vector register width is worth, isolated from everything else.
//
// The same squared-L2 kernel -- eight lanes per group, four independent accumulators, the
// same lane-order final reduction -- built once from 256-bit registers, as the Intel(R)
// AVX2 kernel is, and once from pairs of 128-bit registers, which is the shape the Arm
// kernel has. Same machine, same clock, same instruction mix otherwise, so the ratio is the
// width effect and nothing else.
//
// Run this before concluding that an Arm kernel trails an x86 one "because AVX2 is
// 256-bit": on the part this was written against the width was worth 1.41x, not the 2x the
// register size suggests, because the kernel is partly bound by load bandwidth and by the
// reduction.
//
// A third variant adds a compile-time extent, as `L2::compute<128>` has, to separate the
// benefit of a known trip count from the benefit of the wider register.

#include <cstdio>

#if !defined(__x86_64__) && !defined(__i386__)

int main() {
    std::printf("x86_vector_width: x86 only; this host is not x86.\n");
    return 0;
}

#else

#include <chrono>
#include <cstddef>
#include <immintrin.h>
#include <random>
#include <utility>
#include <vector>

namespace {

constexpr size_t dims = 128;
constexpr size_t vectors = 1024;
constexpr size_t repeats = 4000;

// The reduction SVS uses: lane order, not a pairwise tree. Shared by all three variants so
// it cannot account for any difference between them.
inline float reduce8(const float* lanes) {
    float sum = 0;
    for (int i = 0; i < 8; ++i) {
        sum += lanes[i];
    }
    return sum;
}

// 256-bit: one __m256 per eight-lane group. The Intel(R) AVX2 kernel's shape.
__attribute__((noinline, target("avx2,fma"))) float
l2_256(const float* a, const float* b, size_t n) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m256 c;
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(c, c, s0);
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s1 = _mm256_fmadd_ps(c, c, s1);
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        s2 = _mm256_fmadd_ps(c, c, s2);
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s3 = _mm256_fmadd_ps(c, c, s3);
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    float lanes[8];
    _mm256_storeu_ps(lanes, s0);
    return reduce8(lanes);
}

// 128-bit: two __m128 per eight-lane group. The Arm kernel's shape, transliterated.
__attribute__((noinline, target("avx,fma"))) float
l2_128(const float* a, const float* b, size_t n) {
    __m128 lo0 = _mm_setzero_ps(), hi0 = lo0, lo1 = lo0, hi1 = lo0;
    __m128 lo2 = lo0, hi2 = lo0, lo3 = lo0, hi3 = lo0;
    size_t i = 0;
    for (; i + 32 <= n; i += 32) {
        __m128 c;
        c = _mm_sub_ps(_mm_loadu_ps(a + i), _mm_loadu_ps(b + i));
        lo0 = _mm_fmadd_ps(c, c, lo0);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 4), _mm_loadu_ps(b + i + 4));
        hi0 = _mm_fmadd_ps(c, c, hi0);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 8), _mm_loadu_ps(b + i + 8));
        lo1 = _mm_fmadd_ps(c, c, lo1);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 12), _mm_loadu_ps(b + i + 12));
        hi1 = _mm_fmadd_ps(c, c, hi1);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 16), _mm_loadu_ps(b + i + 16));
        lo2 = _mm_fmadd_ps(c, c, lo2);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 20), _mm_loadu_ps(b + i + 20));
        hi2 = _mm_fmadd_ps(c, c, hi2);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 24), _mm_loadu_ps(b + i + 24));
        lo3 = _mm_fmadd_ps(c, c, lo3);
        c = _mm_sub_ps(_mm_loadu_ps(a + i + 28), _mm_loadu_ps(b + i + 28));
        hi3 = _mm_fmadd_ps(c, c, hi3);
    }
    lo0 = _mm_add_ps(_mm_add_ps(lo0, lo1), _mm_add_ps(lo2, lo3));
    hi0 = _mm_add_ps(_mm_add_ps(hi0, hi1), _mm_add_ps(hi2, hi3));
    float lanes[8];
    _mm_storeu_ps(lanes, lo0);
    _mm_storeu_ps(lanes + 4, hi0);
    return reduce8(lanes);
}

// 256-bit with the extent known at compile time, as the library's fixed-extent kernels have
// it: the trip count is constant, so the loop is fully unrolled and the bound test goes.
//
// The loop is written out again rather than delegating to `l2_256`. That one is `noinline`,
// so a call would pass the extent as a runtime argument and the compiler would never see
// the constant trip count this variant exists to measure.
template <size_t N>
__attribute__((noinline, target("avx2,fma"))) float
l2_256_static(const float* a, const float* b) {
    __m256 s0 = _mm256_setzero_ps(), s1 = s0, s2 = s0, s3 = s0;
    for (size_t i = 0; i + 32 <= N; i += 32) {
        __m256 c;
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i), _mm256_loadu_ps(b + i));
        s0 = _mm256_fmadd_ps(c, c, s0);
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i + 8), _mm256_loadu_ps(b + i + 8));
        s1 = _mm256_fmadd_ps(c, c, s1);
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i + 16), _mm256_loadu_ps(b + i + 16));
        s2 = _mm256_fmadd_ps(c, c, s2);
        c = _mm256_sub_ps(_mm256_loadu_ps(a + i + 24), _mm256_loadu_ps(b + i + 24));
        s3 = _mm256_fmadd_ps(c, c, s3);
    }
    s0 = _mm256_add_ps(_mm256_add_ps(s0, s1), _mm256_add_ps(s2, s3));
    float lanes[8];
    _mm256_storeu_ps(lanes, s0);
    return reduce8(lanes);
}

template <typename Kernel>
std::pair<double, float>
run(Kernel&& kernel, const std::vector<float>& query, const std::vector<float>& data) {
    float checksum = 0;
    auto start = std::chrono::steady_clock::now();
    for (size_t r = 0; r < repeats; ++r) {
        for (size_t i = 0; i < vectors; ++i) {
            checksum += kernel(query.data(), data.data() + i * dims);
        }
    }
    auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();
    return {static_cast<double>(repeats * vectors) / elapsed / 1e6, checksum};
}

} // namespace

int main() {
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

    auto [r256, c256] =
        run([](const float* a, const float* b) { return l2_256(a, b, dims); }, query, data);
    auto [r128, c128] =
        run([](const float* a, const float* b) { return l2_128(a, b, dims); }, query, data);
    auto [rstatic, cstatic] =
        run([](const float* a, const float* b) { return l2_256_static<dims>(a, b); },
            query,
            data);

    std::printf(
        "256-bit, runtime extent (AVX2 shape) : %6.1f Mdist/s  checksum=%.9g\n", r256, c256
    );
    std::printf(
        "128-bit, runtime extent (NEON shape) : %6.1f Mdist/s  checksum=%.9g\n", r128, c128
    );
    std::printf(
        "256-bit, extent 128                  : %6.1f Mdist/s  checksum=%.9g\n",
        rstatic,
        cstatic
    );
    std::printf("width advantage, 128 -> 256 bit      : %.2fx\n", r256 / r128);
    std::printf("compile-time extent, on top          : %.2fx\n", rstatic / r256);
    return 0;
}

#endif // x86
