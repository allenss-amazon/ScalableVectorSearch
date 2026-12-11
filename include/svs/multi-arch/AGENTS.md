# AGENTS.md — include/svs/multi-arch/

SIMD/ISA dispatch macros and per-arch code generation.

`preprocessor.h` holds what every target shares: the element-type pair list and the
instantiation macros. A target's own `<target>/preprocessor.h` includes it and adds one
`SVS_TYPE_PAIRS_<enumerator>` list per ISA level in that target's dispatch surface. Nothing
naming an instruction set belongs in the shared header.

- Include the header that defines any macro which expands into a translation unit's own declarations or definitions. This covers code-generating macros, not inline annotations such as a force-inline, unused, or forwarding marker. A generating macro whose defining header is absent hides what the file actually defines, so its contents cannot be determined by reading the file alone.
