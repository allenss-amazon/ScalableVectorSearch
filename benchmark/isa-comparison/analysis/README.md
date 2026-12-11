# Diagnostic probes

Small programs that answer "why is the kernel this shape?" rather than "how fast is the
library". Each one exists because something looked worth changing until it was measured, and
each is cheap to re-run on a new part before repeating the same reasoning.

They have no SVS dependency. `./build.sh` compiles them; a probe that does not apply to the
host's architecture builds into a program that says so.

```sh
./build.sh
taskset -c 8 ./clock
taskset -c 8 ./arm_kernel_shape
taskset -c 8 ./x86_vector_width
```

Pin to a core and use an idle machine. These are short measurements and are sensitive to
anything else running.

## What each answers

### `clock` — effective core frequency

A dependent chain of one-cycle additions, so iterations are cycles. Run this before
attributing a cross-machine difference to the instruction set; a 40% frequency gap otherwise
gets read as an architectural one. Run it on one core and again on many to tell a sustained
clock from a single-core boost clock.

### `x86_vector_width` — what register width is worth

The same squared-L2 kernel built from 256-bit registers and from pairs of 128-bit registers,
on the same machine at the same clock. The 128-bit variant is the shape the Arm kernel has,
so this isolates width from everything else. A third variant adds a compile-time extent, to
separate a known trip count from a wider register.

### `arm_kernel_shape` — three questions about the Arm kernels

How many independent accumulator chains the kernel wants; what the lane-order reduction
costs against a pairwise `FADDV`; and whether `FMLAL` beats converting binary16 first and
still gives the same answer. Also prints the SVE vector length when built with SVE, which
settles whether a predicated rewrite could be wider before anyone writes one.

FEAT_FHM is enabled for the one function that uses it, not for the translation unit. With
the feature on for the whole file the compiler fuses the convert-then-FMA path into `FMLAL`
too -- that being exactly what `FMLAL` does -- and the comparison becomes `FMLAL` against
itself. The section is also skipped unless the CPU reports the feature at run time, since
enabling it for the compiler does not put the instruction in the silicon.

## What they said

Measured on AWS Graviton 2 (Neoverse-N1), Graviton 4 (Neoverse-V2) and an AMD EPYC 7R13
(Zen 3), one thread, cache-resident, 128 dimensions.

| question | answer |
|---|---|
| effective clock | 2.488 / 2.790 / 3.558 GHz; all three hold it with 16 cores busy |
| SVE vector length on Neoverse-V2 | **128 bits** -- no width over NEON, so SVE2 buys no throughput here |
| accumulator chains | 2 chains beat 4, and 4 beat 8, on both Arm parts (41.0 / 36.7 / 32.1 on Neoverse-N1; 75.8 / 67.8 / 63.2 on Neoverse-V2). The kernel is bound by L1 load bandwidth, not by the floating-point pipelines, so extra chains cost more than they buy -- including on Neoverse-V2, which has twice the SIMD pipes of Neoverse-N1 |
| lane-order reduction | 19.0% on Neoverse-N1, 21.3% on Neoverse-V2, against pairwise `FADDV`. This is the price of agreeing with the Intel(R) AVX2 kernels bit for bit, which the x86 kernels pay too -- `simd::_mm256_reduce_add_ps` is also a lane-order loop |
| `FMLAL` for binary16 | 2.36x on Neoverse-V2 (41.5 to 98.0) and bit-identical. Absent on Neoverse-N1 |
| register width, 128 to 256 bit | 1.50x on Zen 3 -- not the 2x the register size suggests, because the kernel is partly load- and reduction-bound |
| compile-time extent | 1.00x on Zen 3. A known trip count is worth nothing here on its own, the loop being long enough that the bound test is noise |

Two conclusions worth keeping, because they are the ones that are easy to get wrong:

**The f32 kernels are at the memory system's limit, not the pipelines'.** Both Arm parts sit
near their L1 load bandwidth on squared L2, which is why more accumulator chains do not
help, why a wider SVE would not have helped even if the registers had been wider, and why
Graviton 4's extra SIMD pipes show up as a core improvement rather than as something a new
instruction could exploit.

**x86's lead on f32 is three modest factors, not one large one.** Against Neoverse-N1:
clock 1.43x, register width 1.50x, and about 1.24x per cycle at equal width -- the last
being the 128-bit variant here, 65.1 M dist/s at 3.558 GHz, normalized to 2.488 GHz and
compared with this probe's 36.7. Those multiply to 2.66x, against the 2.86x the library's
f32 squared-L2 kernels actually differ by (100.2 against 35.0), leaving 1.08x to the
difference between these probe kernels and the library's. None of it is a software gap.

The ordering reverses on 8-bit integers, where `SDOT`/`UDOT` put the Arm kernels ahead of an
AVX2 level that has no integer path at all, and it narrows on Neoverse-V2, whose extra SIMD
pipes bring the f32 kernels to within 0.68x of AVX2 and its search throughput to parity per
core.
