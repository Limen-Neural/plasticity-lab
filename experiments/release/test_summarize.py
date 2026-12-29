# SPDX-License-Identifier: MIT OR Apache-2.0
"""Regression checks on in-memory copies of the recorded release batches."""

import csv
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path

from summarize import summarize

BASELINE = Path(__file__).resolve().parents[2] / "docs/benchmarks/release-cpu-v0.4.0-2026-12-28.csv"


def recorded_rows():
    with BASELINE.open(newline="", encoding="utf-8") as data:
        return list(csv.DictReader(data))


def training_rows(rows, version):
    for row in rows:
        key = row["version"], row["workload"], row["phase"], row["pass"]
        if key == (version, "synthetic", "train", "sample"):
            yield row


class SummaryTest(unittest.TestCase):
    def assert_rejected(self, rows, message):
        with redirect_stdout(StringIO()) as output, self.assertRaisesRegex(ValueError, message):
            summarize(rows)
        self.assertEqual(output.getvalue(), "")

    def check_durations(self, version):
        for value in ("-1", "0", "NaN", "inf", "-inf", "", str(2**128)):
            with self.subTest(version=version, cpu_ns=value):
                rows = recorded_rows()
                for row in training_rows(rows, version):
                    row["cpu_ns"] = value
                self.assert_rejected(rows, rf"{version}.*sample.*positive integer cpu_ns")

    def test_candidate_durations(self):
        self.check_durations("candidate")

    def test_published_durations(self):
        self.check_durations("published")

    def test_one_bad_late_duration_prevents_partial_report(self):
        for kind in ("warmup", "sample"):
            with self.subTest(kind=kind):
                rows = recorded_rows()
                last = next(row for row in reversed(rows) if row["pass"] == kind)
                last["cpu_ns"] = "0"
                self.assert_rejected(rows, rf"pair 20, {kind}.*cpu_ns")

    def test_unequal_work_across_versions(self):
        for field, value in (("steps", "2000"), ("spikes", "0")):
            with self.subTest(field=field):
                rows = recorded_rows()
                for row in filter(lambda r: r["version"] == "candidate", rows):
                    row[field] = value
                self.assert_rejected(rows, "unequal .*steps, spikes")

    def test_recorded_comparisons_exclude_warmups(self):
        rows = recorded_rows()
        for row in rows:
            if row["pass"] == "warmup":
                row["cpu_ns"] = "1"
        with redirect_stdout(StringIO()) as output:
            summarize(rows)
        changes = [
            line.split()[-1]
            for line in output.getvalue().splitlines()
            if line.startswith("candidate change:")
        ]
        self.assertEqual(changes, ["-24.54%", "-36.51%", "-30.76%", "-49.11%"])
