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

#include "svs/multi-arch/preprocessor.h"

// Alias macro for each ISA level to support targeted combinations per ISA.
//
// Every Arm level covers every type pair, so each list is the whole set. The levels differ
// in which op a pair reaches, not in which pairs they serve: the NEON kernels convert each
// element type to `float` and run one op for all sixteen; the dot-product level adds exact
// integer kernels for the two 8-bit pairs; the FEAT_FHM level adds half-precision
// multiply-add for the binary16 pair's inner product and cosine similarity.
#define SVS_TYPE_PAIRS_NEON SVS_FOR_EACH_TYPE_PAIR
#define SVS_TYPE_PAIRS_NEON_DOTPROD SVS_FOR_EACH_TYPE_PAIR
#define SVS_TYPE_PAIRS_NEON_FHM SVS_FOR_EACH_TYPE_PAIR
