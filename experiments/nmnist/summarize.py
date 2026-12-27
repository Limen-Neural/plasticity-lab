# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify the paired replay design and summarize held-out spike-count AUROC."""

import json
import struct
from itertools import chain
from operator import itemgetter
from pathlib import Path
from statistics import mean, stdev

HERE = Path(__file__).resolve().parent
CONDITIONS = (
    "untrained",
    "aligned",
    "reversed",
    "shuffled",
    "shifted",
    "modulation_disabled",
    "final_reward_only",
)


def auc(rows):
    by_label = [
        [row["spike_count"] for row in rows if row["label"] == label]
        for label in (0, 1)
    ]
    negative, positive = by_label
    return mean((p > n) + 0.5 * (p == n) for p in positive for n in negative)


def key(row):
    return row["seed"], row["condition"]


def sample_key(row):
    return row["id"], row["split"], row["label"]


def serialized_plan(plan):
    result = plan | {"seeds": [str(seed) for seed in plan["seeds"]]}
    for field in ("input_probability", "reward_lr", "threshold"):
        result[field] = struct.unpack("f", struct.pack("f", plan[field]))[0]
    return result


def require_fields(row, expected, context):
    for field, value in expected.items():
        if row[field] != value:
            raise ValueError(f"{context}: mismatched {field}")


def evaluation_keys(rows):
    return [sample_key(row) for row in rows if row["split"] != "train"]


def expected_fields(manifest, plan, pin, ticks):
    training = [row["id"] for row in manifest if row["split"] == "train"]
    return {
        "schema": "plasticity-lab.replay.v1",
        "training_ids": training,
        "pin": pin,
        "frozen_state_preserved": True,
        "frozen_ticks_checked": ticks * len(evaluation_keys(manifest)),
        "plan": serialized_plan(plan),
    }


def validate_records(records, manifest, expected):
    model = expected["pin"]["model"]
    evaluation = evaluation_keys(manifest)
    for row in records:
        require_fields(row, expected, model)
        if evaluation_keys(row["outputs"]) != evaluation:
            raise ValueError(f"{model}: mismatched evaluation samples")


def load(path, manifest, plan, model):
    records = [json.loads(line) for line in path.read_text().splitlines()]
    keys = [
        (str(seed), condition) for seed in plan["seeds"] for condition in CONDITIONS
    ]
    if list(map(key, records)) != keys:
        raise ValueError(f"{path}: incorrect seed/condition grid")
    pin = json.loads((HERE / f"{model}.pin.json").read_bytes())
    validate_records(records, manifest, expected_fields(manifest, plan, pin, ticks=16))
    return dict(zip(keys, records))


def matching_fields(row, other, fields, context):
    require_fields(row, {field: other[field] for field in fields}, context)


def validate_controls(records):
    for (seed, condition), row in records.items():
        initial = records[seed, "untrained"]
        matching_fields(
            row, initial, ("initial_state_sha256", "evaluation_rng_after"), seed
        )
        if condition != "untrained":
            matching_fields(
                row, records[seed, "aligned"], ("training_rng_after",), seed
            )


def held_out(row):
    return [sample for sample in row["outputs"] if sample["split"] == "held_out"]


def spike_rate(rows):
    return sum(x["spike_count"] for x in rows) / sum(x["ticks"] for x in rows)


def report_condition(condition, trials, baseline):
    scores = [auc(rows) for rows in trials]
    rates = [spike_rate(rows) for rows in trials]
    outcomes = list(chain.from_iterable(trials))
    silent = sum(map(itemgetter("silent"), outcomes))
    saturated = sum(map(itemgetter("saturated"), outcomes))
    paired = [score - initial for score, initial in zip(scores, baseline)]
    print(
        f"| {condition} | {mean(scores):.4f} | {mean(paired):+.4f} ± {stdev(paired):.4f} "
        f"| {mean(rates):.4f} | {silent} / {saturated} |"
    )

    return paired


def report_model(records, seeds):
    model = records[seeds[0], "untrained"]["pin"]["model"]
    baseline = [auc(held_out(records[seed, "untrained"])) for seed in seeds]
    print(f"\n{model}")
    print(
        "| Condition | AUROC | Gain vs baseline | Readout spikes/tick | Silent / saturated |"
    )
    print("| --- | ---: | ---: | ---: | ---: |")
    gains = {}
    for condition in CONDITIONS:
        trials = [held_out(records[seed, condition]) for seed in seeds]
        gains[condition] = report_condition(condition, trials, baseline)
    held = held_out(records[seeds[0], "untrained"])
    feature_rate = sum(x["input_count"] for x in held) / (
        128 * sum(x["ticks"] for x in held)
    )
    paired_gains = ", ".join(f"{gain:+.4f}" for gain in gains["aligned"])
    print(
        f"\nHeld-out feature occupancy {feature_rate:.4f}. Aligned gains by seed {paired_gains}."
    )


def summarize(paths):
    manifest = json.loads((HERE / "samples.json").read_bytes())
    plan = json.loads((HERE / "plan.json").read_bytes())
    left = load(paths[0], manifest, plan, "synfire")
    right = load(paths[1], manifest, plan, "neurocuda")
    for run, row in left.items():
        fields = ("initial_state_sha256", "evaluation_seed", "reward_schedule")
        matching_fields(row, right[run], fields, run)
    for records in (left, right):
        validate_controls(records)
        report_model(records, [str(seed) for seed in plan["seeds"]])


if __name__ == "__main__":
    summarize((Path("synfire.jsonl"), Path("neurocuda.jsonl")))
