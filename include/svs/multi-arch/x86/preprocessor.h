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

#include "svs/multi-arch/preprocessor.h"

// Alias macro for each ISA level to support targeted combinations per ISA
#define SVS_TYPE_PAIRS_AVX2 SVS_FOR_EACH_TYPE_PAIR
#define SVS_TYPE_PAIRS_AVX512 SVS_FOR_EACH_TYPE_PAIR
