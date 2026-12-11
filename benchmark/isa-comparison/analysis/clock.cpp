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

// Effective core clock, from a dependent chain of one-cycle integer additions: one add
// retires per cycle, so the iteration count is the cycle count.
//
// Run before attributing a cross-machine difference to the instruction set. Two parts can
// differ by 40% in frequency alone, and a part that boosts on one active core may not hold
// that frequency with many cores busy -- run this on one core and again on several to tell
// a sustained clock from a boost clock.

#include <chrono>
#include <cstdint>
#include <cstdio>
#include <cstdlib>

int main(int argc, char** argv) {
    // About a second on a 2-4 GHz part. Overridable because a loaded machine may need
    // longer to average out, and a slow one shorter.
    uint64_t iterations = 4000000000ULL;
    if (argc > 1) {
        iterations = std::strtoull(argv[1], nullptr, 10);
        if (iterations == 0) {
            std::fprintf(stderr, "Usage: %s [iterations]\n", argv[0]);
            return 1;
        }
    }

    uint64_t counter = 1;
    auto start = std::chrono::steady_clock::now();
    for (uint64_t i = 0; i < iterations; ++i) {
        counter += 1;
        // Keeps the additions in a single dependency chain the compiler cannot vectorize,
        // strength-reduce or fold into a closed form.
        __asm__ __volatile__("" : "+r"(counter)::);
    }
    auto elapsed =
        std::chrono::duration<double>(std::chrono::steady_clock::now() - start).count();

    std::printf(
        "dependent-add chain: %.3f GHz effective (%llu iterations in %.3f s)\n",
        static_cast<double>(iterations) / elapsed / 1e9,
        static_cast<unsigned long long>(iterations),
        elapsed
    );
    return 0;
}
