# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run paired CPU benchmarks to stdout, or summarize a previous CSV on stdin."""

import argparse
import csv
from pathlib import Path
from statistics import quantiles
import subprocess
import sys

HERE = Path(__file__).resolve().parent
TARGET = "x86_64-unknown-linux-gnu"
VERSIONS = ("published", "candidate")
PAIRS = 20


def run():
    binaries = {}
    for version in VERSIONS:
        directory = HERE / version
        subprocess.run(
            ["cargo", "build", "--locked", "--release", "--target", TARGET,
             "--target-dir", "target"],
            cwd=directory, check=True,
        )
        binaries[version] = directory / "target" / TARGET / "release" / "release-cpu"

    print("pair,version,pass,workload,phase,steps,spikes,cpu_ns")
    for pair in range(1, PAIRS + 1):
        for version in VERSIONS if pair % 2 else reversed(VERSIONS):
            rows = subprocess.check_output([binaries[version]], text=True)
            for row in rows.splitlines():
                print(f"{pair},{version},{row}")
            sys.stdout.flush()


def summarize():
    rows = list(csv.DictReader(sys.stdin))
    for workload in ("synthetic", "synfire"):
        for phase in ("train", "frozen"):
            medians = []
            for version in VERSIONS:
                group = [r for r in rows if (r["workload"], r["phase"], r["version"])
                         == (workload, phase, version)]
                counts = {(r["steps"], r["spikes"]) for r in group}
                if len(counts) != 1:
                    raise ValueError(f"inconsistent or missing counts: {counts}")
                expected = [(i, p) for i in range(1, PAIRS + 1) for p in ("warmup", "sample")]
                if [(int(r["pair"]), r["pass"]) for r in group] != expected:
                    raise ValueError("incomplete or duplicated pairs")
                ms = [int(r["cpu_ns"]) / 1e6 for r in group if r["pass"] == "sample"]
                q1, mid, q3 = quantiles(ms, n=4, method="inclusive")
                medians.append(mid)
                print(workload, phase, version, *counts.pop(),
                      f"{mid:.3f} ms [{q1:.3f}, {q3:.3f}]")
            print(f"candidate change: {100 * (medians[1] / medians[0] - 1):+.2f}%")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--summary", action="store_true")
    if parser.parse_args().summary:
        summarize()
    else:
        run()
