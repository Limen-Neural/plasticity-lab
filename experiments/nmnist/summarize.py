# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify the paired replay design and summarize held-out spike-count AUROC."""

import argparse
import json
import struct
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


def load(path, manifest, plan):
    expected_plan = plan | {"seeds": [str(s) for s in plan["seeds"]]}
    for key in ("input_probability", "reward_lr", "threshold"):
        expected_plan[key] = struct.unpack("f", struct.pack("f", plan[key]))[0]
    records = [json.loads(line) for line in path.read_text().splitlines()]
    keys = [
        (str(seed), condition) for seed in plan["seeds"] for condition in CONDITIONS
    ]
    if [(row["seed"], row["condition"]) for row in records] != keys:
        raise ValueError(f"{path}: incorrect seed/condition grid")
    training = [sample["id"] for sample in manifest if sample["split"] == "train"]
    expected_eval = [
        (sample["id"], sample["split"], sample["label"])
        for sample in manifest
        if sample["split"] != "train"
    ]
    for row in records:
        output = [x for x in row["outputs"] if x["split"] != "train"]
        if (
            row["schema"] != "plasticity-lab.replay.v1"
            or row["training_ids"] != training
            or [(x["id"], x["split"], x["label"]) for x in output] != expected_eval
            or row["pin"] != records[0]["pin"]
            or row["pin"]["channels"] != 128
            or row["pin"]["ticks"] != 16
            or not row["frozen_state_preserved"]
            or row["frozen_ticks_checked"] != 16 * len(expected_eval)
            or row["plan"] != expected_plan
        ):
            raise ValueError(
                f"{path}: mismatched protocol or failed frozen-state check"
            )
    return dict(zip(keys, records))


def summarize(paths):
    manifest = json.loads((HERE / "samples.json").read_bytes())
    plan = json.loads((HERE / "plan.json").read_bytes())
    left, right = (load(path, manifest, plan) for path in paths)
    for key, a in left.items():
        b = right[key]
        for field in ("initial_state_sha256", "evaluation_seed", "reward_schedule"):
            if a[field] != b[field]:
                raise ValueError(f"{key}: models differ in {field}")
    for records in (left, right):
        model = next(iter(records.values()))["pin"]["model"]
        seeds = [str(seed) for seed in plan["seeds"]]
        baseline = {}
        print(f"\n{model}")
        print(
            "| Condition | AUROC | Gain vs baseline | Readout spikes/tick | Silent / saturated |"
        )
        print("| --- | ---: | ---: | ---: | ---: |")
        for condition in CONDITIONS:
            scores, rates = [], []
            silent = saturated = 0
            for seed in seeds:
                row = records[seed, condition]
                initial = records[seed, "untrained"]
                if any(
                    row[field] != initial[field]
                    for field in ("initial_state_sha256", "evaluation_rng_after")
                ):
                    raise ValueError(
                        f"{model} {seed}: unmatched initialization or evaluation RNG"
                    )
                if condition != "untrained" and (
                    row["training_rng_after"]
                    != records[seed, "aligned"]["training_rng_after"]
                ):
                    raise ValueError(f"{model} {seed}: unmatched training RNG")
                held = [x for x in row["outputs"] if x["split"] == "held_out"]
                rates.append(
                    sum(x["spike_count"] for x in held) / sum(x["ticks"] for x in held)
                )
                silent += sum(x["silent"] for x in held)
                saturated += sum(x["saturated"] for x in held)
                score = auc(held)
                if condition == "untrained":
                    baseline[seed] = score
                scores.append(score)
            gains = [score - baseline[seed] for seed, score in zip(seeds, scores)]
            print(
                f"| {condition} | {mean(scores):.4f} | {mean(gains):+.4f} ± {stdev(gains):.4f} "
                f"| {mean(rates):.4f} | {silent} / {saturated} |"
            )
            if condition == "aligned":
                paired_gains = ", ".join(f"{gain:+.4f}" for gain in gains)
        held = [x for x in initial["outputs"] if x["split"] == "held_out"]
        feature_rate = sum(x["input_count"] for x in held) / (
            128 * sum(x["ticks"] for x in held)
        )
        print(
            f"\nHeld-out feature occupancy {feature_rate:.4f}. Aligned gains by seed {paired_gains}."
        )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("synfire", type=Path)
    parser.add_argument("neurocuda", type=Path)
    args = parser.parse_args()
    summarize((args.synfire, args.neurocuda))
