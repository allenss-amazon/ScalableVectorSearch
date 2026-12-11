# AGENTS.md — benchmark/isa-comparison/analysis/

Diagnostic probes for kernel shape, independent of SVS. README.md records what each answers
and what it answered.

- A probe isolates one variable and prints a ratio. If it needs the library to run, it
  belongs in the parent directory instead.
- Build at the baseline architecture, so that a probe reports what the shipped baseline
  kernels would do. A probe needing a feature beyond the baseline enables it for the one
  function that uses it, and checks the capability at run time before calling it: the
  compiler flag does not put the instruction in the silicon, and the whole-file flag lets
  the compiler fuse the comparison's control arm into the thing being measured.
- Every probe builds on every host. One that does not apply to the host's architecture
  compiles into a program that says so, rather than failing the build.
- Record the measured answer in README.md next to the question. The point of keeping these
  is to avoid repeating the reasoning, which needs the numbers, the parts they came from, and
  the conclusion.
