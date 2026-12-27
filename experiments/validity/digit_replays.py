# SPDX-License-Identifier: MIT OR Apache-2.0
"""Load and validate the matched MNIST and N-MNIST replay batches."""

import gzip
import json
from itertools import product

from mnist import replay as mnist
from nmnist import summarize as nmnist
from replay_pins import checked, read_json
from reporting import SEEDS


def check_split_overlap(samples, feature_key, context):
    """Reject IDs or exact contents shared by different readout splits."""
    for identity in (lambda sample: sample["id"], feature_key):
        splits = {}
        for sample in samples:
            key = identity(sample)
            split = sample["split"]
            if splits.setdefault(key, split) != split:
                raise ValueError(f"{context}: cross-split overlap at {sample['id']}")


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
