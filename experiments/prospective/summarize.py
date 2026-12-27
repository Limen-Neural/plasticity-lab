# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify and summarize the locked fresh replays from the scratch directory."""

import gzip
import hashlib
import json
from collections import Counter
from pathlib import Path
from statistics import mean, stdev
from struct import pack, unpack

SEEDS = (7, 19, 42, 73, 101)
BENCHMARKS = ("ring", "0-1", "3-8", "nmnist-synfire", "nmnist-neurocuda")
CONTROLS = ("aligned", "reversed", "shuffled", "shifted", "final_reward_only",
            "modulation_disabled", "untrained", "input_only")


def require(condition, message):
    if not condition:
        raise ValueError(message)


def load(base, suffix):
    return json.loads(Path(f"{base}.{suffix}").read_bytes())


def digit_score(rows, field):
    negative, positive = (Counter(row[field] for row in rows if row["label"] == label)
                          for label in (0, 1))
    return (sum(a * b * ((p > n) + (p >= n))
                for n, a in negative.items() for p, b in positive.items()),
            2 * negative.total() * positive.total())


def ring_score(rows, samples, input_only):
    hits = [0, 0]
    possible = [0, 0]
    for row, sample in zip(rows, samples, strict=True):
        fired = set(row["spike_ticks"])
        for tick, channels in enumerate(sample["spikes"]):
            if channels:
                phase = int(channels[0] != 0)
                possible[phase] += 50 if input_only else 1
                hits[phase] += len(channels) if input_only else tick in fired
    target, off = possible
    return hits[0] * off - hits[1] * target, target * off


def validate(row, train, evaluation, base, assignment, plan, pin, markers):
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
    signed = [2 * s["label"] - 1 for s in train]
    final = max(i for i, value in enumerate(signed) if value == 1)
    actual = [event["reward"] for event in schedule]
    expected = {
        "reversed": [-v for v in signed],
        "permutation": assignment,
        "final_reward_only": [int(i == final) for i in range(len(train))],
    }.get(condition, signed)
    if condition == "shuffled":
        require(sorted(actual) == sorted(signed) and
                actual not in (signed, [-v for v in signed]), "invalid shuffled schedule")
    else:
        require(actual == expected, f"incorrect reward values for {condition}")
    anchors = {event["id"]: event["tick"] for event in plan.get("reward_events", [])}
    shift = plan["shift_ticks"] if condition == "shifted" else 0
    require([(e["id"], e["tick"]) for e in schedule] ==
            [(s["id"], anchors.get(s["id"], pin["ticks"]) + plan["delay_ticks"] - shift)
             for s in train], "incorrect reward timing or ID")


def replay_scores(base, is_ring):
    samples = load(base, "json")["samples"]
    held = [s for s in samples if s["split"] == "held_out"]
    train = [s for s in samples if s["split"] == "train"]
    evaluation = [(s["id"], s["split"], s["label"], sum(map(len, s["spikes"])))
                  for s in samples if s["split"] != "train"]
    pin = load(base, "pin.json")
    plan = load(base, "plan.json")
    assignments = load(base, "assignments.json")
    require(hashlib.sha256(Path(f"{base}.json").read_bytes()).hexdigest() == pin["trace_sha256"],
            f"{base}: trace hash mismatch")
    require(plan["seeds"] == list(SEEDS) and len(assignments) == (6 if is_ring else 999),
            f"{base}: unexpected seed or permutation count")
    # The replay stores full-width seed strings and the exact f32 plan values.
    plan["seeds"] = [str(seed) for seed in plan["seeds"]]
    for key in ("threshold", "input_probability", "reward_lr"):
        plan[key], = unpack("f", pack("f", plan[key]))
    scores, diagnostics, markers, final_id = {}, {}, {}, None
    denominators = set()
    ticks = 0
    with gzip.open(f"{base}.replay.jsonl.gz", "rt") as replay:
        for line in replay:
            row = json.loads(line)
            cond = row["condition"]
            key = row["assignment_index"] if cond == "permutation" else cond
            seed = int(row["seed"])
            require((key, seed) not in scores, f"{base}: duplicate replay")
            assignment = assignments[key] if cond == "permutation" else None
            validate(row, train, evaluation, base, assignment, plan, pin, markers)
            ticks += row["frozen_ticks_checked"]
            if cond == "final_reward_only":
                paid, = [e["id"] for e in row["reward_schedule"] if e["reward"] == 1]
                require(final_id in (None, paid), f"{base}: final payout differs across seeds")
                final_id = paid
            rows = [o for o in row["outputs"] if o["split"] == "held_out"]
            score = (ring_score(rows, held, False) if is_ring else digit_score(rows, "spike_count"))
            scores[key, seed], denominator = score
            denominators.add(denominator)
            if cond != "permutation":
                diagnostics[key, seed] = (
                    sum(o["silent"] for o in rows), sum(o["saturated"] for o in rows),
                    sum(all(tick in o["spike_ticks"] for tick, channels in enumerate(s["spikes"])
                            if channels) for o, s in zip(rows, held, strict=True)) if is_ring else 0
                )
            if cond == "aligned":
                raw = ring_score(rows, held, True) if is_ring else digit_score(rows, "input_count")
                require(not is_ring or raw[0] == 0, "unexpected ring input contrast")
                scores["input_only", seed] = 0 if is_ring else raw[0]
    denominator, = denominators
    require(set(scores) == {(key, seed) for key in (*CONTROLS, *range(len(assignments)))
                            for seed in SEEDS}, f"{base}: missing or extra rows")
    return scores, diagnostics, denominator, final_id, ticks


def paired(values):
    return f"{mean(values):+.5f} ± {stdev(values):.5f}"


def report_order(base, is_ring):
    scores, diag, denom, final_id, ticks = replay_scores(base, is_ring)
    ref = [scores["aligned", seed] for seed in SEEDS]
    draws = 6 if is_ring else 999
    exceed = sum(sum(scores[k, seed] for seed in SEEDS) >= sum(ref) for k in range(draws))
    p = (exceed + (not is_ring)) / (draws + (not is_ring))
    passed_effect = mean(ref) > (0 if is_ring else denom / 2)
    print(f"\n### {base}\n")
    print(f"Permutation p = {p:.4f} ({exceed}/{draws} assignments at least as high as aligned). "
          f"Final positive payout: `{final_id}`. Frozen-state checks: {ticks:,} ticks.\n")
    print("| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | "
          "Silent / saturated / post-onset ceiling |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    for key in CONTROLS:
        values = [scores[key, seed] for seed in SEEDS]
        gains = [(a - b) / denom for a, b in zip(ref, values, strict=True)]
        wins = sum(gain > 0 for gain in gains)
        if key != "aligned":
            passed_effect &= 50 * (sum(ref) - sum(values)) >= len(SEEDS) * denom and wins >= 4
        cells = " | ".join(f"{value / denom:.5f}" for value in values)
        counts = " / ".join(map(str, map(sum, zip(*(diag[key, s] for s in SEEDS))))) \
            if key != "input_only" else "—"
        print(f"| {key} | {cells} | {paired(gains)} | {wins} | {counts} |")
    return (p, passed_effect, [a / denom for a in ref],
            [(a - scores["final_reward_only", seed]) / denom
             for a, seed in zip(ref, SEEDS, strict=True)])


def check_order_pair(name):
    forward, backward = (load(f"{name}-{order}", "json")["samples"]
                         for order in ("forward", "backward"))
    count = sum(s["split"] == "train" for s in forward)
    require(forward[:count][::-1] == backward[:count] and forward[count:] == backward[count:],
            f"{name}: order comparison changed samples")
    forward, backward = (load(f"{name}-{order}", "assignments.json")
                         for order in ("forward", "backward"))
    require([row[::-1] for row in forward] == backward,
            f"{name}: assignments no longer attach to same IDs")


def main():
    for name in BENCHMARKS:
        check_order_pair(name)
    print("# LIM-1425 locked evaluation results\n")
    print("Seed SD describes paired variation on fixed examples. The ceiling column applies only "
          "to the synthetic ring and counts outputs firing on every post-onset tick. "
          "Permutation tests compare integer score numerators. Backward p-values are descriptive.")
    for name in BENCHMARKS:
        forward, backward = [report_order(f"{name}-{order}", name == "ring")
                             for order in ("forward", "backward")]
        for label, a, b in zip(("Aligned", "Aligned minus final-only"), forward[2:],
                               backward[2:], strict=True):
            delta = [y - x for x, y in zip(a, b, strict=True)]
            print(f"\n{label}, backward minus forward: "
                  + ", ".join(f"{value:+.5f}" for value in delta) + f" ({paired(delta)} SD).")
        passes = forward[0] <= 0.01 and forward[1] and backward[1]
        effect = f"forward {'pass' if forward[1] else 'fail'}, backward {'pass' if backward[1] else 'fail'}"
        print(f"\nAttribution gate: **{'passed' if passes else 'did not pass'}** "
              f"(effect criteria: {effect}).")


if __name__ == "__main__":
    main()
