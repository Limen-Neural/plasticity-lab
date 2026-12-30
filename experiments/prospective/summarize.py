# SPDX-License-Identifier: MIT OR Apache-2.0
"""Verify and summarize the locked fresh replays from the scratch directory."""

from collections import Counter
from statistics import mean, stdev

from replay_validation import load, read_inputs, require, verified_rows

SEEDS = (7, 19, 42, 73, 101)
BENCHMARKS = ("ring", "0-1", "3-8", "nmnist-synfire", "nmnist-neurocuda")
CONTROLS = ("aligned", "reversed", "shuffled", "shifted", "final_reward_only",
            "modulation_disabled", "untrained", "input_only")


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


def held_score(rows, held, is_ring):
    return ring_score(rows, held, False) if is_ring else digit_score(rows, "spike_count")


def post_onset_ceiling(output, sample):
    active_ticks = {tick for tick, channels in enumerate(sample["spikes"]) if channels}
    return active_ticks.issubset(output["spike_ticks"])


def output_counts(rows, held, is_ring):
    ceiling = sum(map(post_onset_ceiling, rows, held)) if is_ring else 0
    return sum(o["silent"] for o in rows), sum(o["saturated"] for o in rows), ceiling


def final_payout(row):
    paid, = [event["id"] for event in row["reward_schedule"] if event["reward"] == 1]
    return paid


def score_rows(records, held, is_ring):
    for condition, seed, row in records:
        rows = [o for o in row["outputs"] if o["split"] == "held_out"]
        numerator, denominator = held_score(rows, held, is_ring)
        yield (condition, seed), numerator, denominator, row["frozen_ticks_checked"]
        if condition == "aligned":
            yield ("input_only", seed), input_score(rows, held, is_ring), denominator, 0


def collect_scores(scored, base, draws):
    scores = {}
    denominators = set()
    ticks = 0
    for key, numerator, denominator, checked_ticks in scored:
        require(key not in scores, f"{base}: duplicate replay")
        scores[key] = numerator
        denominators.add(denominator)
        ticks += checked_ticks
    denominator, = denominators
    expected = {(key, seed) for key in (*CONTROLS, *range(draws)) for seed in SEEDS}
    require(set(scores) == expected, f"{base}: missing or extra rows")
    return scores, denominator, ticks


def track_controls(records, held, is_ring, controls):
    diagnostics, final_ids = controls
    for condition, seed, row in records:
        if isinstance(condition, str):
            rows = [o for o in row["outputs"] if o["split"] == "held_out"]
            diagnostics[condition, seed] = output_counts(rows, held, is_ring)
        if condition == "final_reward_only":
            final_ids.add(final_payout(row))
        yield condition, seed, row


def replay_scores(base, is_ring):
    draws = 6 if is_ring else 999
    samples, assignments, inputs = read_inputs(base, SEEDS, draws)
    held = [s for s in samples if s["split"] == "held_out"]
    diagnostics, final_ids = {}, set()
    records = verified_rows(base, assignments, inputs)
    controls = track_controls(records, held, is_ring, (diagnostics, final_ids))
    scores, denominator, ticks = collect_scores(score_rows(controls, held, is_ring), base, draws)
    final_id, = final_ids
    return scores, diagnostics, denominator, final_id, ticks


def input_score(rows, held, is_ring):
    if not is_ring:
        return digit_score(rows, "input_count")[0]
    numerator, _ = ring_score(rows, held, True)
    require(numerator == 0, "unexpected ring input contrast")
    return numerator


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
    passed_effect &= report_controls(scores, diag, denom, ref)
    return (p, passed_effect, [a / denom for a in ref],
            [(a - scores["final_reward_only", seed]) / denom
             for a, seed in zip(ref, SEEDS, strict=True)])


def meets_minimum(ref, values, denom, wins):
    return 50 * (sum(ref) - sum(values)) >= len(SEEDS) * denom and wins >= 4


def report_controls(scores, diag, denom, ref):
    print("| Condition | 7 | 19 | 42 | 73 | 101 | Aligned − control (mean ± SD) | Wins | "
          "Silent / saturated / post-onset ceiling |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    effects = []
    for key in CONTROLS:
        values = [scores[key, seed] for seed in SEEDS]
        gains = [(a - b) / denom for a, b in zip(ref, values, strict=True)]
        wins = sum(gain > 0 for gain in gains)
        if key != "aligned":
            effects.append(meets_minimum(ref, values, denom, wins))
        print_control(key, ([value / denom for value in values], gains, wins), diag)
    return all(effects)


def print_control(key, measurements, diag):
    values, gains, wins = measurements
    cells = " | ".join(f"{value:.5f}" for value in values)
    counts = "—"
    if key != "input_only":
        totals = map(sum, zip(*(diag[key, seed] for seed in SEEDS)))
        counts = " / ".join(map(str, totals))
    print(f"| {key} | {cells} | {paired(gains)} | {wins} | {counts} |")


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
        report_benchmark(name)


def report_benchmark(name):
    forward, backward = [report_order(f"{name}-{order}", name == "ring")
                         for order in ("forward", "backward")]
    report_order_delta(forward, backward)
    report_gate(forward, backward)


def report_order_delta(forward, backward):
    for label, a, b in zip(("Aligned", "Aligned minus final-only"), forward[2:],
                           backward[2:], strict=True):
        delta = [y - x for x, y in zip(a, b, strict=True)]
        print(f"\n{label}, backward minus forward: "
              + ", ".join(f"{value:+.5f}" for value in delta) + f" ({paired(delta)} SD).")


def report_gate(forward, backward):
    passes = forward[0] <= 0.01 and forward[1] and backward[1]
    effect = f"forward {'pass' if forward[1] else 'fail'}, backward {'pass' if backward[1] else 'fail'}"
    print(f"\nAttribution gate: **{'passed' if passes else 'did not pass'}** "
          f"(effect criteria: {effect}).")


if __name__ == "__main__":
    main()
