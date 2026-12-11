# AGENTS.md — include/svs/multi-arch/arm/

Per-ISA-level translation units for the Arm distance kernels, and the element-type pair
lists the dispatch surface instantiates them over.

- One `<infix>.cpp` per row of `SVS_ISA_LEVELS` in `cmake/dispatch-surface-arm.cmake`; the
  infix names the file and the object library, and the row's middle field is the `-march`
  it is compiled at.
- Include the header that defines any macro which expands into a translation unit's own
  declarations or definitions.
