# ISA-level benchmark comparison

Measures what a SIMD instruction set is worth to SVS, on one machine or across several.

Every program here selects a distance-kernel ISA level explicitly instead of letting the
library pick the strongest one the CPU reports. That is the whole point: it lets one machine
be measured at each level it supports, so "what did these kernels buy" is answered on fixed
hardware rather than inferred by comparing two different machines.

Levels: `none` (the portable scalar fallback), `avx2`, `avx512`, `avx512vnni`, `neon`,
`neon_dotprod`, `neon_fhm`. A level the CPU does not support is refused with a diagnostic
rather than run -- forcing one does not fall back, it executes instructions that are not
there.

## Programs

| | |
|---|---|
| `prepare_index` | builds the Vamana index the search benchmark loads. Run once; share the output. |
| `search_bench` | end-to-end search throughput and recall at one ISA level |
| `kernel_bench` | distance-kernel throughput alone, cache-resident, with a checksum |
| `bitcheck` | prints the exact bit pattern of every kernel result, for comparing levels and machines |

`build.sh` compiles them, `fetch_corpus.sh` downloads the dataset, `run_matrix.sh` runs the
grid, `summarize.py` turns the CSVs into tables.

`analysis/` holds diagnostic probes that answer why a kernel is shaped the way it is --
effective clock, register width, accumulator depth, reduction cost, `FMLAL`. They have no
SVS dependency and record their measured answers in their own README.

## Running it

These programs are built outside CMake, against an already-built SVS tree, because the
comparison usually involves two trees -- a modified one and a pristine one -- from one set of
sources.

```sh
# 1. Build SVS itself. Any configuration works; this is the tree being measured.
cd /path/to/svs
cmake -B build -G Ninja -DCMAKE_BUILD_TYPE=Release
cmake --build build -j

# 2. Build these programs against it.
cd benchmark/isa-comparison
./build.sh /path/to/svs /path/to/svs/build ./bin

# 3. Fetch the dataset (500 MB extracted; not in the repository).
./fetch_corpus.sh ~/corpus

# 4. Build the index once. Keep it: every scenario must search the same graph.
./bin/prepare_index ~/corpus/sift/sift_base.fvecs ~/corpus/sift1m_index 32

# 5. Run the grid at each level this machine supports, then summarize.
./run_matrix.sh ./bin ~/corpus ./results mymachine none neon_dotprod
python3 summarize.py ./results --baseline mymachine_none
```

`run_matrix.sh` writes one CSV per cell, named `kernel_<tag>_<isa>.csv` and
`search_<tag>_<isa>_<threads>t.csv`. The tag names the machine and build, so results from
several hosts can be copied into one directory and summarized together.

The grid is two thread counts and five timed passes per cell by default, which is a few
minutes per level; the scalar baseline at one thread is the slowest cell. Both are
overridable:

```sh
THREADS="1 16 64" REPEATS=20 ./run_matrix.sh ./bin ~/corpus ./results mymachine neon_dotprod
```

### Comparing a change against upstream

Build the programs twice, against each tree, and tag the runs differently:

```sh
./build.sh ~/svs          ~/svs/build          ./bin
./build.sh ~/svs-upstream ~/svs-upstream/build ./bin-upstream

./run_matrix.sh ./bin          ~/corpus ./results mine     none neon_dotprod
./run_matrix.sh ./bin-upstream ~/corpus ./results upstream none
```

A tree with no dispatch surface for its target -- upstream SVS on AArch64 -- compiles the
kernels into these programs instead of linking a per-ISA archive. `build.sh` handles both.

### Comparing machines

Copy the index directory, the query file and the groundtruth file to each machine and run
the same grid there. Do not rebuild the index per machine: construction is parallel and its
graph depends on thread interleaving, so two machines that built their own would be
comparing two graphs rather than two sets of kernels.

## Reading the output

**Recall is the correctness check.** An ISA level changes how a distance is computed, never
which neighbours are found, so `recall_at_10` must be identical in every cell at a given
window. `summarize.py` prints a warning if it is not; treat the performance numbers as
invalid until that is explained.

**The kernel checksum is the other correctness check.** `kernel_bench` accumulates every
distance it computes and prints the total. It must match across every level and every
machine. `summarize.py` checks this too.

**`relative_spread`** is `(max - min) / median` over the repeats. Above about 0.05, find the
interference before believing a difference smaller than the spread. `summarize.py` flags
cells that exceed it.

**`bitcheck`** is the strongest check available: it prints the raw `float` bits of every
kernel result for a fixed input, so two levels or two machines can be diffed directly.

```sh
./bin/bitcheck neon_dotprod > /tmp/a.txt
./bin/bitcheck neon_fhm     > /tmp/b.txt
diff /tmp/a.txt /tmp/b.txt   # empty: the two levels agree bit for bit
```

## Things that will mislead you

Measured while developing this; all of them changed conclusions.

- **Thread count is not monotonic on a multi-socket host.** On a 2-socket, 4-NUMA-node
  machine, 16 memory-local cores beat 64 cores spread across nodes. Pin deliberately
  (`numactl --physcpubind=0-15 --membind=0`) and say which configuration a number came from.
- **A per-socket comparison can handicap the host it is meant to be fair to.**
  `--membind=0` confines a multi-node machine to one node's memory controllers while a
  single-node machine of the same core count keeps all of its own. The one-thread row and
  the each-host-at-its-best row are the two that survive scrutiny.
- **The kernel ratio is not the search ratio.** Distance arithmetic is roughly 40% of search
  time on the machines tried, so an 8x kernel win showed up as 1.6x end to end. Report both;
  `kernel_bench` and `search_bench` exist separately for this reason.
- **Check the clock before blaming the code.** A dependent-add loop measures the effective
  frequency in a few seconds and rules out a frequency difference, which otherwise gets
  attributed to the instruction set.
- **A short timed region measures the timer.** The repeat counts here are set so each timed
  sample is milliseconds, not microseconds. Lowering them makes `relative_spread`
  meaningless rather than small.

## Dataset

ANN_SIFT1M, from the TEXMEX corpus at INRIA Rennes: 1,000,000 base vectors of 128 float32,
10,000 queries, 100-nearest-neighbour groundtruth under squared Euclidean distance. 128 is in
`svs::distance::supported_dim_list`, so the search exercises the fixed-extent kernels rather
than the dynamic-extent ones.

`search_bench` and `prepare_index` are compiled for 128 dimensions. Another dataset means
changing `dims` in both and rebuilding; `search_bench` checks the query file against it and
refuses a mismatch rather than silently measuring the dynamic-extent kernels.
