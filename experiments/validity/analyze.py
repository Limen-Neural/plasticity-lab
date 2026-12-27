# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify pinned replay bytes and print the LIM-1425 matched control tables."""

import argparse
import hashlib
import json
import sys
from pathlib import Path
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from digit_replays import mnist_records, nmnist_records
from mnist import replay as mnist
from nmnist import summarize as nmnist
from order_sensitivity import report_order
from replay_pins import checked, read_json
from reporting import SEEDS, report, score_auc

EXPERIMENTS = Path(__file__).resolve().parents[1]


def synfire_records():
    raw = checked("synfire", (EXPERIMENTS / "synfire/results.jsonl").read_bytes(), 35)
    external = EXPERIMENTS.parent / "fixtures/external"
    trace = (external / "synfire.json").read_bytes()
    samples = json.loads(trace)["samples"]
    pin = read_json(external / "synfire.pin.json")
    if hashlib.sha256(trace).hexdigest() != pin["trace_sha256"]:
        raise ValueError("Synfire trace digest mismatch")
    plan = read_json(EXPERIMENTS / "synfire/plan.json")
    records = mnist.index_runs(raw, SEEDS)
    expected = nmnist.expected_fields(samples, plan, pin, ticks=20)
    nmnist.validate_records(records.values(), samples, expected)
    nmnist.validate_controls(records)
    phases = {
        sample["id"]: {
            tick: int(group[0] != 0)
            for tick, group in enumerate(sample["spikes"]) if group
        }
        for sample in samples if sample["split"] == "held_out"
    }

    def score(rows):
        hits = [0, 0]
        for row in rows:
            for tick in row["spike_ticks"]:
                if tick in phases[row["id"]]:
                    hits[phases[row["id"]][tick]] += 1
        return (7 * hits[0] - 2 * hits[1]) / 42

    return records, score


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, epilog="Read the paired raw JSONL artifact from LIM-1193 on stdin."
    )
    parser.parse_args()
    paired_nmnist = sys.stdin.buffer.read()
    with TemporaryDirectory() as folder:
        directory = Path(folder)
        synfire, phase_score = synfire_records()
        mnist_batches = mnist_records(directory)
        nmnist_batches = nmnist_records(paired_nmnist, directory)
        report("Synthetic Synfire", synfire, phase_score, input_baseline=False)
        summaries = {}
        for (pair, order), records in mnist_batches.items():
            summaries[pair, order] = report(
                f"MNIST {pair} ({order})", records, score_auc, input_baseline=True
            )
        for pair in mnist.PAIRS:
            report_order(pair, mnist_batches, summaries)
        for model, records in nmnist_batches.items():
            report(f"N-MNIST {model}", records, score_auc, input_baseline=True)


if __name__ == "__main__":
    main()
