# Copyright 2026 Intel Corporation
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

#####
##### The dispatch surface for the AArch64 distance kernels.
#####
##### The AArch64 counterpart of cmake/dispatch-surface.cmake, which documents the
##### bookkeeping both files follow: this is the single place this target's ISA levels are
##### written down, and the generated header, the per-level object libraries, and the
##### instruction budget each is compiled at all follow from it.
#####
##### The generated header is svs/core/distance/dispatch_surface_arm.h, named apart from
##### the x86 one because a header-only consumer picks up the committed copy for the target
##### it is building for.
#####

##
## List of supported dimensions; kernels will be available for these dimensions
##
## The same extents as the x86 surface. They are not shared from one list because each
## surface sizes its own generated header, and a target is free to carry a different set;
## the extents a *consumer* may ask for are `svs::distance::supported_dim_list`, which both
## must agree with.
##

set(SVS_SUPPORTED_DIMS 64 96 100 128 160 200 512 768)

##
## ISA mapping
##
## Format is "ENUM|arch|infix", as in cmake/dispatch-surface.cmake.
##
## NEON is Advanced SIMD alone, which the AArch64 base ABI guarantees, so its budget is
## the baseline architecture and its kernels run on every AArch64 CPU.
##
## NEON_DOTPROD adds FEAT_DotProd (SDOT/UDOT): optional in Armv8.2-A and mandatory from
## Armv8.4-A, so it is named as an extension to the oldest architecture that may carry it
## rather than by raising the baseline. Its floating-point kernels are the NEON ones
## recompiled at that budget; what the level adds is the exact integer kernels for the
## 8-bit element types.
##

## NEON_FHM adds FEAT_FHM (FMLAL/FMLAL2), which multiplies binary16 operands straight into
## a binary32 accumulator. Optional from Armv8.2-A; present on Neoverse-V1 and -V2, absent
## on Neoverse-N1. It is a superset of NEON_DOTPROD -- its 8-bit kernels are that level's --
## so its budget names both extensions and its runtime predicate requires both.
##
set(SVS_ISA_LEVELS
    "NEON|armv8-a|neon"
    "NEON_DOTPROD|armv8.2-a+dotprod|dotprod"
    "NEON_FHM|armv8.2-a+dotprod+fp16fml|fhm"
)
