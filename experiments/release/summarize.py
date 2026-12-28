# SPDX-License-Identifier: MIT OR Apache-2.0
"""Summarize paired release CPU measurements from CSV on stdin."""

import csv
import sys
from collections import defaultdict
from itertools import product
from statistics import quantiles

VERSIONS = ("published", "candidate")
PASSES = list(product(range(1, 21), ("warmup", "sample")))


def quartiles(rows):
    if [(int(r["pair"]), r["pass"]) for r in rows] != PASSES:
        raise ValueError("incomplete or duplicated pairs")
    ms = [int(r["cpu_ns"]) / 1e6 for r in rows if r["pass"] == "sample"]
    return quantiles(ms, n=4, method="inclusive")


def compare(workload, phase, rows):
    counts = {(int(r["steps"]), int(r["spikes"])) for r in rows}
    if len(counts) != 1:
        raise ValueError(f"{workload} {phase}: missing or unequal (steps, spikes): {counts}")
    steps, spikes = counts.pop()
    medians = []
    for version in VERSIONS:
        group = [r for r in rows if r["version"] == version]
        q1, mid, q3 = quartiles(group)
        medians.append(mid)
        print(workload, phase, version, steps, spikes, f"{mid:.3f} ms [{q1:.3f}, {q3:.3f}]")
    print(f"candidate change: {100 * (medians[1] / medians[0] - 1):+.2f}%")


def summarize(rows):
    groups = defaultdict(list)
    for row in rows:
        groups[row["workload"], row["phase"]].append(row)
    for workload, phase in product(("synthetic", "synfire"), ("train", "frozen")):
        compare(workload, phase, groups[workload, phase])


if __name__ == "__main__":
    summarize(csv.DictReader(sys.stdin))
