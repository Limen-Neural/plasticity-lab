# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify and summarize the locked fresh replays from the scratch directory."""

import gzip
import hashlib
import json
from pathlib import Path
from struct import pack, unpack


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(base, suffix):
    return json.loads(Path(f"{base}.{suffix}").read_bytes())


def validate(row, replay, assignment, markers):
    train, evaluation, base, plan, pin = replay
    untrained = row["condition"] == "untrained"
    outputs = row["outputs"] if untrained else row["outputs"][len(train):]
    require(row["pin"] == pin and row["plan"] == plan, f"{base}: replay input mismatch")
    require(row["training_ids"] == [s["id"] for s in train], f"{base}: train IDs")
    require([(o["id"], o["split"], o["label"], o["input_count"]) for o in outputs] ==
            evaluation,
            f"{base}: evaluation examples")
    require(row["frozen_state_preserved"] and
            row["frozen_ticks_checked"] == len(evaluation) * pin["ticks"],
            f"{base}: frozen-state drift or incomplete check")
    names = ["initial_state_sha256", "evaluation_seed", "evaluation_rng_after"]
    if not untrained:
        names.append("training_rng_after")
    for key in names:
        value = row[key]
        marker = (row["seed"], key)
        require(value == markers.setdefault(marker, value), f"{base}: RNG or initialization mismatch")
    check_schedule(row, train, assignment, plan, pin)


def check_schedule(row, train, assignment, plan, pin):
    condition = row["condition"]
    schedule = row["reward_schedule"]
    if condition == "untrained":
        require(not schedule, "untrained reward schedule")
        return
    check_rewards(condition, schedule, train, assignment)
    check_timing(condition, schedule, train, plan, pin["ticks"])


def check_rewards(condition, schedule, train, assignment):
    signed = [2 * s["label"] - 1 for s in train]
    final = max(i for i, value in enumerate(signed) if value == 1)
    actual = [event["reward"] for event in schedule]
    expected_reverse = [-v for v in signed]
    expected = {
        "reversed": expected_reverse,
        "permutation": assignment,
        "final_reward_only": [int(i == final) for i in range(len(train))],
    }.get(condition, signed)
    if condition == "shuffled":
        require(sorted(actual) == sorted(signed), "unbalanced shuffled schedule")
        require(actual not in (signed, expected_reverse), "invalid shuffled schedule")
    else:
        require(actual == expected, f"incorrect reward values for {condition}")


def check_timing(condition, schedule, train, plan, ticks):
    anchors = {event["id"]: event["tick"] for event in plan.get("reward_events", [])}
    shift = plan["shift_ticks"] if condition == "shifted" else 0
    require([(e["id"], e["tick"]) for e in schedule] ==
            [(s["id"], anchors.get(s["id"], ticks) + plan["delay_ticks"] - shift)
             for s in train], "incorrect reward timing or ID")


def read_inputs(base, seeds, draws):
    samples = load(base, "json")["samples"]
    train = [s for s in samples if s["split"] == "train"]
    evaluation = [(s["id"], s["split"], s["label"], sum(map(len, s["spikes"])))
                  for s in samples if s["split"] != "train"]
    pin = load(base, "pin.json")
    plan = load(base, "plan.json")
    assignments = load(base, "assignments.json")
    require(hashlib.sha256(Path(f"{base}.json").read_bytes()).hexdigest() == pin["trace_sha256"],
            f"{base}: trace hash mismatch")
    require(plan["seeds"] == list(seeds) and len(assignments) == draws,
            f"{base}: unexpected seed or permutation count")
    # The replay stores full-width seed strings and the exact f32 plan values.
    plan["seeds"] = [str(seed) for seed in plan["seeds"]]
    for key in ("threshold", "input_probability", "reward_lr"):
        plan[key], = unpack("f", pack("f", plan[key]))
    return samples, assignments, (train, evaluation, base, plan, pin)


def verified_rows(base, assignments, inputs):
    markers = {}
    with gzip.open(f"{base}.replay.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key = row.get("assignment_index", row["condition"])
            assignment = assignments[key] if row["condition"] == "permutation" else None
            validate(row, inputs, assignment, markers)
            yield key, int(row["seed"]), row
