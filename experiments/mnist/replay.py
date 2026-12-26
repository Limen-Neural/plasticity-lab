# SPDX-License-Identifier: MIT OR Apache-2.0
"""Run the shared offline replay, check matched controls and score held-out counts."""

import argparse
import csv
import gzip
import hashlib
import io
import json
import subprocess
import tempfile
from pathlib import Path

HERE = Path(__file__).resolve().parent
PLAN = HERE / "plan.json"
CONDITIONS = {"untrained", "aligned", "reversed", "shuffled", "shifted",
              "modulation_disabled", "final_reward_only"}


def auc(negative, positive):
    wins = sum((p > n) + 0.5 * (p == n) for p in positive for n in negative)
    return wins / (len(negative) * len(positive))


def counts(record, field):
    by_label = ([], [])
    for trial in record["outputs"]:
        if trial["split"] == "held_out":
            by_label[trial["label"]].append(trial[field])
    return by_label


def check_match(record, aligned, samples):
    trained = record["condition"] != "untrained"
    for key in ("pin", "plan", "initial_state_sha256", "training_ids",
                "evaluation_seed", "evaluation_rng_after"):
        if record[key] != aligned[key]:
            raise ValueError(f"unmatched {key}")
    if trained and record["training_rng_after"] != aligned["training_rng_after"]:
        raise ValueError("unmatched training RNG")
    expected = samples if trained else samples[64:]
    for trial, sample in zip(record["outputs"], expected, strict=True):
        if any(trial[key] != sample[key] for key in ("id", "split", "label")):
            raise ValueError("unmatched trial")
        if trial["input_count"] != sum(map(len, sample["spikes"])):
            raise ValueError("unmatched input spikes")
    if not record["frozen_state_preserved"] or record["frozen_ticks_checked"] != 160 * 16:
        raise ValueError("incomplete frozen evaluation")
    if record["condition"] == "shuffled":
        rewards = [event["reward"] for event in record["reward_schedule"]]
        labels = [event["reward"] for event in aligned["reward_schedule"]]
        if sorted(rewards) != sorted(labels) or rewards in (labels, [-x for x in labels]):
            raise ValueError("invalid reward shuffle")


def score(writer, pair, order, raw, samples):
    records = {}
    for line in raw.splitlines():
        row = json.loads(line)
        key = (row["seed"], row["condition"])
        if key in records:
            raise ValueError(f"duplicate run: {key}")
        records[key] = row
    seeds = json.loads(PLAN.read_bytes())["seeds"]
    if records.keys() != {(str(s), c) for s in seeds for c in CONDITIONS}:
        raise ValueError("incomplete seed/condition matrix")
    inputs = counts(records[str(seeds[0]), "untrained"], "input_count")
    baseline = (auc(*inputs), *map(sum, inputs))
    for seed in map(str, seeds):
        aligned = records[seed, "aligned"]
        reference = counts(aligned, "spike_count")
        aligned_auc = auc(*reference)
        for condition in sorted(CONDITIONS):
            row = records[seed, condition]
            check_match(row, aligned, samples)
            spikes = counts(row, "spike_count")
            value = auc(*spikes)
            held = [s for s in row["outputs"] if s["split"] == "held_out"]
            writer.writerow([
                pair, order, seed, condition, *baseline, value, *map(sum, spikes),
                aligned_auc - value, spikes == reference,
                sum(s["silent"] for s in held), sum(s["saturated"] for s in held),
                row["weight_change_l1"], row["frozen_ticks_checked"], row["frozen_state_preserved"],
                row["pin"]["trace_sha256"],
            ])


def replay(binary, directory, pair, writer):
    path = HERE / f"{pair}.json"
    samples = json.loads(path.read_bytes())["samples"]
    for order in ("forward", "backward"):
        if order == "backward":
            pin = json.loads(path.with_suffix(".pin.json").read_bytes())
            samples[:64] = reversed(samples[:64])
            path = directory / f"{pair}.json"
            trace = json.dumps({"channels": 256, "samples": samples}, separators=(",", ":")).encode()
            pin["trace_sha256"] = hashlib.sha256(trace).hexdigest()
            path.write_bytes(trace)
            path.with_suffix(".pin.json").write_text(json.dumps(pin), encoding="ascii")
        raw = subprocess.check_output([binary, PLAN, path])
        score(writer, pair, order, raw, samples)
        yield raw


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("binary", type=Path)
    parser.add_argument("--write", action="store_true", help="replace results instead of checking")
    args = parser.parse_args()
    summary = io.StringIO()
    writer = csv.writer(summary, lineterminator="\n")
    writer.writerow("pair order seed condition input_auc input_neg input_pos auc spikes_neg spikes_pos "
                    "aligned_minus_auc same_counts_as_aligned silent saturated weight_change_l1 "
                    "frozen_ticks_checked frozen_state_preserved trace_sha256".split())
    with tempfile.TemporaryDirectory() as tmp:
        raw = b"".join(batch for pair in ("0-1", "3-8")
                       for batch in replay(args.binary.resolve(), Path(tmp), pair, writer))
    archive = HERE / "replay.jsonl.gz"
    table = HERE / "scores.csv"
    if args.write:
        archive.write_bytes(gzip.compress(raw, mtime=0))
        table.write_bytes(summary.getvalue().encode())
    elif gzip.decompress(archive.read_bytes()) != raw or table.read_bytes() != summary.getvalue().encode():
        raise ValueError("replay or score mismatch")
    print("uncompressed JSONL SHA-256:", hashlib.sha256(raw).hexdigest())


if __name__ == "__main__":
    main()
