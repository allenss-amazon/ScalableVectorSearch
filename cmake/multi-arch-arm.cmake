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

# The AArch64 counterpart of cmake/multi-arch.cmake: one object library per ISA level,
# each compiling that level's translation unit at the instruction budget its row in
# cmake/dispatch-surface-arm.cmake names.
include("${CMAKE_CURRENT_LIST_DIR}/dispatch-levels.cmake")
include("${CMAKE_CURRENT_LIST_DIR}/generate-dispatch-surface.cmake")
svs_generate_dispatch_surface(arm SVS_DISPATCH_TU_SPECS SVS_GENERATED_DISPATCH_HEADER)

# AArch64 names its tuning target after a CPU, so unlike the x86 levels -- which pair
# `-march=haswell` with `-mtune=haswell` -- there is no tuning name implied by a baseline
# architecture string. The default is the compiler's own generic model, which is the right
# choice for a binary that must run well on any AArch64 part. A deployment that knows its
# CPU can name it here; `-mtune` only reorders instructions, so a binary tuned for one core
# still runs correctly on every other core at the same `-march`.
set(SVS_ARM_TUNE "" CACHE STRING
    "-mtune target for the AArch64 distance kernels, e.g. neoverse-v2 (default: generic)"
)

set(SVS_ARM_OBJECT_FILES)
foreach(tu_spec IN LISTS SVS_DISPATCH_TU_SPECS)
    svs_parse_tu_spec("${tu_spec}" src level arch infix)

    # Keyed on infix rather than arch: an -march string such as `armv8.2-a+dotprod` is not
    # a valid cmake target name, and the surface declaration already requires infixes to
    # be unique.
    set(lib_name "svs_arm_${infix}")
    add_library(${lib_name} INTERFACE)
    target_compile_options(${lib_name} INTERFACE -march=${arch})
    if(SVS_ARM_TUNE)
        target_compile_options(${lib_name} INTERFACE -mtune=${SVS_ARM_TUNE})
    endif()

    set(obj_name svs_arm_${infix}_obj)
    add_library(${obj_name} OBJECT ${src})
    target_link_libraries(
        ${obj_name} PRIVATE ${SVS_LIB} svs::compile_options fmt::fmt ${lib_name}
    )
    list(APPEND SVS_ARM_OBJECT_FILES $<TARGET_OBJECTS:${obj_name}>)
endforeach()

add_library(svs_arm_objects STATIC ${SVS_ARM_OBJECT_FILES})
target_link_libraries(svs_export INTERFACE svs_arm_objects)

install(
    TARGETS svs_arm_objects
    EXPORT svs-targets
    INCLUDES DESTINATION ${CMAKE_INSTALL_INCLUDEDIR}
)
