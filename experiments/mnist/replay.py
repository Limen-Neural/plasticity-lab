# SPDX-License-Identifier: MIT OR Apache-2.0
"""Prepare backward traces and score the shared runner's matched MNIST records."""

import argparse
import gzip
import hashlib
import json
from itertools import product
from operator import itemgetter, neg
from pathlib import Path

HERE = Path(__file__).resolve().parent
PAIRS = ("0-1", "3-8")
CONDITIONS = ("aligned", "final_reward_only", "modulation_disabled", "reversed",
              "shifted", "shuffled", "untrained")
HEADER = ("pair,order,seed,condition,input_auc,input_neg,input_pos,auc,spikes_neg,spikes_pos,"
          "aligned_minus_auc,same_counts_as_aligned,silent,saturated,weight_change_l1,"
          "frozen_ticks_checked,frozen_state_preserved,trace_sha256\n")


def auc(negative, positive):
    wins = sum((p > n) + 0.5 * (p == n) for p, n in product(positive, negative))
    return wins / (len(negative) * len(positive))


def held_out(record):
    return [trial for trial in record["outputs"] if trial["split"] == "held_out"]


def counts(trials, field):
    by_label = ([], [])
    for trial in trials:
        by_label[trial["label"]].append(trial[field])
    return by_label


def check_trials(outputs, samples):
    identity = itemgetter("id", "split", "label")
    for trial, sample in zip(outputs, samples, strict=True):
        if identity(trial) != identity(sample):
            raise ValueError("unmatched trial")
        if trial["input_count"] != sum(map(len, sample["spikes"])):
            raise ValueError("unmatched input spikes")


def check_shuffle(record, aligned):
    reward = itemgetter("reward")
    rewards = list(map(reward, record["reward_schedule"]))
    labels = list(map(reward, aligned["reward_schedule"]))
    if sorted(rewards) != sorted(labels) or rewards in (labels, list(map(neg, labels))):
        raise ValueError("invalid reward shuffle")


def check_match(record, aligned, samples):
    trained = record["condition"] != "untrained"
    keys = ("pin", "plan", "initial_state_sha256", "training_ids",
            "evaluation_seed", "evaluation_rng_after")
    if trained:
        keys += ("training_rng_after",)
    identity = itemgetter(*keys)
    if identity(record) != identity(aligned):
        raise ValueError("unmatched plan, inputs, initial state or RNG")
    check_trials(record["outputs"], samples if trained else samples[64:])
    if not record["frozen_state_preserved"] or record["frozen_ticks_checked"] != 160 * 16:
        raise ValueError("incomplete frozen evaluation")


def index_runs(raw, seeds):
    records = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = (row["seed"], row["condition"])
        if key in records:
            raise ValueError(f"duplicate run: {key}")
        records[key] = row
    if records.keys() != set(product(seeds, CONDITIONS)):
        raise ValueError("incomplete seed/condition matrix")
    return records


def metrics(row, reference, aligned_auc):
    held = held_out(row)
    spikes = counts(held, "spike_count")
    value = auc(*spikes)
    return (value, *map(sum, spikes), aligned_auc - value, spikes == reference,
            sum(map(itemgetter("silent"), held)), sum(map(itemgetter("saturated"), held)),
            row["weight_change_l1"], row["frozen_ticks_checked"], row["frozen_state_preserved"])


def seed_metrics(records, seed, samples, digest):
    aligned = records[seed, "aligned"]
    if aligned["pin"]["trace_sha256"] != digest:
        raise ValueError("unmatched trace")
    check_shuffle(records[seed, "shuffled"], aligned)
    reference = counts(held_out(aligned), "spike_count")
    aligned_auc = auc(*reference)
    for condition in CONDITIONS:
        row = records[seed, condition]
        check_match(row, aligned, samples)
        yield condition, metrics(row, reference, aligned_auc)


def score(raw, trace, pair, order):
    samples = json.loads(trace)["samples"]
    digest = hashlib.sha256(trace).hexdigest()
    seeds = [str(int(seed)) for seed in json.loads((HERE / "plan.json").read_bytes())["seeds"]]
    records = index_runs(raw, seeds)
    inputs = counts(held_out(records[seeds[0], "untrained"]), "input_count")
    baseline = (auc(*inputs), *map(sum, inputs))
    for seed in seeds:
        for condition, values in seed_metrics(records, seed, samples, digest):
            yield summary_line((pair, order, seed, condition), baseline + values, digest)


def summary_line(key, values, digest):
    # Only fixed identifiers, numeric measurements and a computed digest enter the CSV.
    if not all(isinstance(value, (float, int)) for value in values):
        raise ValueError("non-numeric replay metric")
    return ",".join((*key, *map(str, values), digest)) + "\n"


def prepare(directory, pair):
    pin = json.loads((HERE / f"{pair}.pin.json").read_bytes())
    data = json.loads((HERE / f"{pair}.json").read_bytes())
    samples = data["samples"]
    samples[:64] = reversed(samples[:64])
    trace = json.dumps(data, separators=(",", ":")).encode()
    pin["trace_sha256"] = hashlib.sha256(trace).hexdigest()
    (directory / f"{pair}.json").write_bytes(trace)
    (directory / f"{pair}.pin.json").write_text(json.dumps(pin), encoding="ascii")


def results(directory):
    batches = []
    lines = [HEADER]
    for pair in PAIRS:
        for order, folder in (("forward", HERE), ("backward", directory)):
            trace = (folder / f"{pair}.json").read_bytes()
            raw = (directory / f"{pair}-{order}.jsonl").read_bytes()
            lines.extend(score(raw, trace, pair, order))
            batches.append(raw)
    return b"".join(batches), "".join(lines).encode()


def publish_results(raw, summary, write):
    archive = HERE / "replay.jsonl.gz"
    table = HERE / "scores.csv"
    if write:
        archive.write_bytes(gzip.compress(raw, mtime=0))
        table.write_bytes(summary)
    elif gzip.decompress(archive.read_bytes()) != raw or table.read_bytes() != summary:
        raise ValueError("replay or score mismatch")
    print("uncompressed JSONL SHA-256:", hashlib.sha256(raw).hexdigest())


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--prepare", action="store_true", help="prepare reversed training traces")
    mode.add_argument("--write", action="store_true", help="replace results instead of checking")
    args = parser.parse_args()
    if args.prepare:
        for pair in PAIRS:
            prepare(args.directory, pair)
        return
    publish_results(*results(args.directory), args.write)


if __name__ == "__main__":
    main()
