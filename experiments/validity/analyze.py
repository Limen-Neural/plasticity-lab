# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify pinned replay bytes and print the LIM-1425 matched control tables."""

import argparse
import gzip
import hashlib
import json
import sys
from pathlib import Path
from itertools import product
from tempfile import TemporaryDirectory

EXPERIMENTS = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(EXPERIMENTS))
from mnist import replay as mnist
from nmnist import summarize as nmnist
from reporting import SEEDS, report, report_order, score_auc

DIGESTS = {
    "synfire": "e8675db15acd72500b2b142ef4052a047ad9920d695d75cc15d6a7a4e1b480d6",
    "mnist": "e8ad58a6c7ece9902f2c0fcb7e81bfcbece5743f9a6645cd44dc2ba831f959a0",
    "nmnist-synfire": "3a206ec4bc3ba18e01899fc59f153e4eb78d195ee5b901c68ae321494c565b62",
    "nmnist-neurocuda": "b7c9b4e748c8bd224789332ab42e32490ed0e3c595e3f186c14fa291145b4f05",
}


def checked(name, data, count):
    digest = hashlib.sha256(data).hexdigest()
    if digest != DIGESTS[name]:
        raise ValueError(f"{name}: expected SHA-256 {DIGESTS[name]}, got {digest}")
    if len(data.splitlines()) != count:
        raise ValueError(f"{name}: expected {count} records")
    return data


def read_json(path):
    return json.loads(path.read_bytes())


def check_split_overlap(samples, feature_key, context):
    """Reject IDs or exact contents shared by different readout splits."""
    for identity in (lambda sample: sample["id"], feature_key):
        splits = {}
        for sample in samples:
            key = identity(sample)
            split = sample["split"]
            if splits.setdefault(key, split) != split:
                raise ValueError(f"{context}: cross-split overlap at {sample['id']}")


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


def validate_mnist_order(pair, forward, backward):
    fields = ("initial_state_sha256", "evaluation_seed", "evaluation_rng_after")
    for key, row in forward.items():
        reversed_row = backward[key]
        nmnist.matching_fields(row, reversed_row, fields, key)
        if row["training_ids"] != reversed_row["training_ids"][::-1]:
            raise ValueError(f"{pair} {key}: expected reversed training order")


def validate_mnist_results(directory, raw):
    regenerated, summary = mnist.results(directory)
    if regenerated != raw or summary != (mnist.HERE / "scores.csv").read_bytes():
        raise ValueError("MNIST replay or score mismatch")


def mnist_records(directory):
    raw = checked("mnist", gzip.decompress((mnist.HERE / "replay.jsonl.gz").read_bytes()), 140)
    lines = raw.splitlines(keepends=True)
    batches = {}
    for index, (pair, order) in enumerate(product(mnist.PAIRS, ("forward", "backward"))):
        batch = b"".join(lines[index * 35:(index + 1) * 35])
        (directory / f"{pair}-{order}.jsonl").write_bytes(batch)
        batches[pair, order] = mnist.index_runs(batch, SEEDS)

    for pair in mnist.PAIRS:
        mnist.prepare(directory, pair)
    validate_mnist_results(directory, raw)
    for pair in mnist.PAIRS:
        samples = read_json(mnist.HERE / f"{pair}.json")["samples"]
        check_split_overlap(samples, lambda row: json.dumps(row["spikes"]), pair)
        validate_mnist_order(pair, batches[pair, "forward"], batches[pair, "backward"])
    return batches


def nmnist_records(raw_replay, directory):
    lines = raw_replay.splitlines(keepends=True)
    models = {"pabogdan/nmnistcnn": "synfire", "Krishnav1234/neurocuda-cnn-nmnist-snn": "neurocuda"}
    streams = {model: bytearray() for model in models.values()}
    for line in lines:
        streams[models[json.loads(line)["pin"]["model"]]].extend(line)
    manifest = read_json(nmnist.HERE / "samples.json")
    check_split_overlap(manifest, lambda row: row["sha256"], "N-MNIST")
    plan = read_json(nmnist.HERE / "plan.json")
    batches = {}
    for model, raw in streams.items():
        replay = directory / f"nmnist-{model}.jsonl"
        replay.write_bytes(checked(f"nmnist-{model}", raw, 35))
        batches[model] = nmnist.load(replay, manifest, plan, model)
        nmnist.validate_controls(batches[model])
    for key, row in batches["synfire"].items():
        nmnist.matching_fields(row, batches["neurocuda"][key],
                               ("initial_state_sha256", "evaluation_seed", "reward_schedule"),
                               key)
    return batches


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
