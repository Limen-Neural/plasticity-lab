# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify and summarize the locked fresh replays from the scratch directory."""

import gzip
import hashlib
import json
from pathlib import Path
from struct import pack, unpack


from reward_schedule import check_locked_shuffle, check_schedule, require


def load(base, suffix):
    return json.loads(Path(f"{base}.{suffix}").read_bytes())


def is_integer(value):
    return isinstance(value, int) and not isinstance(value, bool)


def check_spike_payload(output, duration):
    context = f"{output['id']}: evaluation spike payload"
    ticks = output.get("spike_ticks")
    require(isinstance(ticks, list), f"{context}: expected a tick list")
    require(all(is_integer(tick) and 0 <= tick < duration for tick in ticks),
            f"{context}: invalid spike tick")
    count = len(ticks)
    require(len(set(ticks)) == count, f"{context}: duplicate spike tick")
    require(is_integer(output.get("ticks")) and output["ticks"] == duration,
            f"{context}: incorrect duration")
    require(is_integer(output.get("spike_count")) and output["spike_count"] == count,
            f"{context}: inconsistent spike count")
    require(output.get("silent") is (count == 0) and
            output.get("saturated") is (count == duration), f"{context}: inconsistent flags")


def check_evaluation(outputs, evaluation, base, duration):
    require([(o["id"], o["split"], o["label"], o["input_count"]) for o in outputs] ==
            evaluation,
            f"{base}: evaluation examples")
    for output in outputs:
        check_spike_payload(output, duration)


def evaluation_outputs(row, train):
    outputs = row["outputs"]
    if row["condition"] == "untrained":
        return outputs
    prefix = outputs[:len(train)]
    require([(o["id"], o["split"]) for o in prefix] ==
            [(sample["id"], "train") for sample in train], "incorrect training output IDs or splits")
    return outputs[len(train):]


def validate(row, replay, assignment, markers):
    train, evaluation, base, plan, pin = replay
    raw_seed = row.get("seed")
    require(raw_seed in plan["seeds"], f"{base}: expected canonical seed from plan")
    seed = int(raw_seed)
    untrained = row["condition"] == "untrained"
    outputs = evaluation_outputs(row, train)
    require(row["pin"] == pin and row["plan"] == plan, f"{base}: replay input mismatch")
    require(row["training_ids"] == [s["id"] for s in train], f"{base}: train IDs")
    check_evaluation(outputs, evaluation, base, pin["ticks"])
    require(row["frozen_state_preserved"] and
            row["frozen_ticks_checked"] == len(evaluation) * pin["ticks"],
            f"{base}: frozen-state drift or incomplete check")
    names = ["initial_state_sha256", "evaluation_seed", "evaluation_rng_after"]
    if not untrained:
        names.append("training_rng_after")
    for key in names:
        value = row[key]
        marker = (seed, key)
        require(value == markers.setdefault(marker, value), f"{base}: RNG or initialization mismatch")
    check_schedule(row, train, assignment, (plan, pin["ticks"]))
    check_locked_shuffle(row, base)
    return seed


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


def replay_assignment(row, assignments):
    condition = row["condition"]
    if condition != "permutation":
        require("assignment_index" not in row, "named condition has an assignment index")
        return condition, None
    index = row.get("assignment_index")
    require(is_integer(index),
            "permutation requires an integer assignment index")
    require(0 <= index < len(assignments), "permutation assignment index out of range")
    return index, assignments[index]


def verified_rows(base, assignments, inputs):
    markers = {}
    with gzip.open(f"{base}.replay.jsonl.gz", "rt") as stream:
        for line in stream:
            row = json.loads(line)
            key, assignment = replay_assignment(row, assignments)
            seed = validate(row, inputs, assignment, markers)
            yield key, seed, row
