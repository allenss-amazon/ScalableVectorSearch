#!/usr/bin/env python3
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

"""Turns the CSVs run_matrix.sh writes into comparison tables.

Discovers cells from the file names rather than from a hardcoded list, so a directory
holding results from any set of machines and ISA levels summarizes without editing this
script. Pass --baseline to express every column as a ratio against one cell.
"""

import argparse
import csv
import pathlib
import re
import sys

SEARCH = re.compile(r"^search_(?P<cell>.+)_(?P<threads>\d+)t\.csv$")
KERNEL = re.compile(r"^kernel_(?P<cell>.+)\.csv$")


def read(path):
    with path.open() as handle:
        return list(csv.DictReader(line for line in handle if not line.startswith("#")))


def search_cells(results):
    cells = {}
    for path in sorted(results.glob("search_*.csv")):
        match = SEARCH.match(path.name)
        if not match:
            continue
        threads = int(match.group("threads"))
        cells.setdefault(threads, {})[match.group("cell")] = read(path)
    return cells


def kernel_cells(results):
    cells = {}
    for path in sorted(results.glob("kernel_*.csv")):
        match = KERNEL.match(path.name)
        if match:
            cells[match.group("cell")] = read(path)
    return cells


def table(title, note, header, rows):
    print(f"\n### {title}\n")
    if note:
        print(f"{note}\n")
    print("| " + " | ".join(header) + " |")
    print("|" + "---|" * len(header))
    for row in rows:
        print("| " + " | ".join(row) + " |")


def search_tables(results, baseline):
    for threads, cells in sorted(search_cells(results).items()):
        names = sorted(cells)
        windows = [r["window_size"] for r in next(iter(cells.values()))]
        recall_key = next(k for k in next(iter(cells.values()))[0] if k.startswith("recall"))

        # Recall must not depend on the ISA level. Report it once, and say so if it does.
        recalls = {
            tuple(r[recall_key] for r in rows) for rows in cells.values()
        }
        note = (
            f"Median QPS over the repeats in each run. Columns are cells named by "
            f"`search_<cell>_{threads}t.csv`."
        )
        if len(recalls) != 1:
            note += (
                "\n\n**Recall differs between cells, which it must not: the ISA level "
                "changes only how a distance is computed, never which neighbours are "
                "found. Treat these numbers as invalid until that is explained.**"
            )

        header = ["window", "recall@10"] + names
        if baseline and baseline in cells:
            header += [f"vs {baseline}"]
        rows = []
        for i, window in enumerate(windows):
            cell_values = [float(cells[n][i]["qps"]) for n in names]
            row = [window, next(iter(recalls))[i]] + [f"{v:,.0f}" for v in cell_values]
            if baseline and baseline in cells:
                base = float(cells[baseline][i]["qps"])
                best = max(cell_values)
                row += [f"{best / base:.2f}x" if base else "-"]
            rows.append(row)
        table(f"Search throughput, {threads} thread{'s' if threads != 1 else ''}", note, header, rows)

        # Variance, so a wide run is visible rather than buried.
        worst = {
            n: max(float(r["relative_spread"]) for r in cells[n]) for n in names
        }
        flagged = {n: v for n, v in worst.items() if v > 0.05}
        if flagged:
            print(
                "\n> Wide spread (max-min over median, above 0.05) in: "
                + ", ".join(f"{n} {v:.2f}" for n, v in sorted(flagged.items()))
                + ". Look for an interfering process or a thread-placement effect before "
                "trusting differences smaller than the spread."
            )


def kernel_tables(results):
    cells = kernel_cells(results)
    if not cells:
        return
    names = sorted(cells)
    pairs = [r["type_pair"] for r in next(iter(cells.values()))]

    for key, pretty in [
        ("l2_Mdist_per_s", "squared L2"),
        ("ip_Mdist_per_s", "inner product"),
        ("cosine_Mdist_per_s", "cosine similarity"),
    ]:
        rows = []
        for i, pair in enumerate(pairs):
            rows.append([pair] + [f"{float(cells[n][i][key]):,.1f}" for n in names])
        table(
            f"Kernel throughput, {pretty} (million distances/s, 1 thread)",
            "Cache-resident, so this is the arithmetic rate rather than the rate the "
            "search sees.",
            ["element types"] + names,
            rows,
        )

    # The checksums are the correctness half: every cell computes the same values.
    mismatched = [
        pair
        for i, pair in enumerate(pairs)
        if len({cells[n][i]["checksum"] for n in names}) != 1
    ]
    print()
    if mismatched:
        print(
            "**Checksums differ for: "
            + ", ".join(mismatched)
            + ". The ISA levels are not computing the same values; this is a correctness "
            "failure, not a performance result.**"
        )
    else:
        print(f"Checksums identical across all {len(names)} cells.")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("results", type=pathlib.Path, nargs="?", default=pathlib.Path("results"))
    parser.add_argument(
        "--baseline",
        help="cell name to express the best column against, e.g. g4up_none",
    )
    args = parser.parse_args()
    if not args.results.is_dir():
        sys.exit(f"{args.results} is not a directory")
    kernel_tables(args.results)
    search_tables(args.results, args.baseline)


if __name__ == "__main__":
    main()
