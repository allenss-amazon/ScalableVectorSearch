# AGENTS.md — benchmark/isa-comparison/

Standalone programs for measuring one distance-kernel ISA level at a time, on one machine or
across several. See README.md for how to run them.

- These are built by `build.sh` against an already-built SVS tree, not by the main CMake
  build, because a comparison usually spans two trees. Keep it that way: a CMake target
  could only ever build against its own project.
- An ISA level is forced by patching `svs::detail::avx_runtime_flags`, which the library
  itself never does. Any new level must be added to `isa_levels.h` together with the
  capabilities it requires, so that forcing it on a CPU without them is refused rather than
  executed.
- Every program prints something that must be invariant across levels -- recall, a checksum,
  a bit pattern. Keep that: it is what distinguishes a speedup from a changed answer.
- Report distributions, not single figures, and keep each timed sample long enough that it
  measures the machine rather than the clock. `stats.h` carries the helper.
- Do not commit datasets. Fetch them with a script that records provenance.
- `analysis/` is for probes that isolate one variable and need no SVS build; see its own
  AGENTS.md.
