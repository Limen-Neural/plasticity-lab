# SPDX-License-Identifier: MIT OR Apache-2.0
"""Score and format the cross-model replay comparisons."""

from statistics import mean, stdev

from mnist import replay as mnist
from nmnist import summarize as nmnist

SEEDS = ("7", "19", "42", "73", "101")


def score_auc(rows, field="spike_count"):
    return mnist.auc(*mnist.counts(rows, field))


def diagnostics(trials, field, vectors):
    exact = sum(
        [row[field] for row in rows] == vector
        for rows, vector in zip(trials, vectors, strict=True)
    )
    silent = sum(row["silent"] for rows in trials for row in rows)
    saturated = sum(row["saturated"] for rows in trials for row in rows)
    return f"{exact}/{len(SEEDS)} | {silent} / {saturated}"


def report_row(condition, values, delta, counts):
    wtl = "/".join(
        str(sum((d > 0) - (d < 0) == sign for d in delta))
        for sign in (1, 0, -1)
    )
    cells = " | ".join(f"{value:.5f}" for value in values)
    print(f"| {condition} | {cells} | {mean(values):.5f} | "
          f"{mean(delta):+.5f} ± {stdev(delta):.5f} | {wtl} | {counts} |")


def held_out_trials(records, condition):
    return [nmnist.held_out(records[seed, condition]) for seed in SEEDS]


def report_conditions(records, score, ref, field):
    vectors = [[row[field] for row in examples] for examples in held_out_trials(records, "aligned")]
    summaries = {}
    for condition in nmnist.CONDITIONS:
        trials = held_out_trials(records, condition)
        values = list(map(score, trials))
        delta = [a - b for a, b in zip(ref, values, strict=True)]
        summaries[condition] = delta
        report_row(condition, values, delta, diagnostics(trials, field, vectors))
    return summaries["final_reward_only"]


def report(title, records, score, input_baseline):
    print(f"\n### {title}\n")
    print("| Condition | 7 | 19 | 42 | 73 | 101 | Mean | Aligned − condition (mean ± SD) | W/T/L | Exact vectors | Silent / saturated |")
    print("| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: |")
    aligned = held_out_trials(records, "aligned")
    field = "spike_count" if input_baseline else "spike_ticks"
    ref = list(map(score, aligned))
    final_gap = report_conditions(records, score, ref, field)
    if input_baseline:
        values = [score_auc(rows, "input_count") for rows in aligned]
        delta = [a - b for a, b in zip(ref, values, strict=True)]
        report_row("input only", values, delta, "— | —")
    ticks = sum(row["frozen_ticks_checked"] for row in records.values())
    print(f"\nFrozen-state checks passed on {ticks:,} evaluation ticks.")
    return ref, final_gap


def report_order(pair, batches, summaries):
    forward, backward = (summaries[pair, order] for order in ("forward", "backward"))
    print(f"\n**{pair} order sensitivity.**")
    for order in ("forward", "backward"):
        row = batches[pair, order][SEEDS[0], "final_reward_only"]
        payout, = (event for event in row["reward_schedule"] if event["reward"] > 0)
        print(f"Last positive in {order} order: `{payout['id']}`.")
    for label, original, reversed_order in zip(
        ("Aligned AUROC", "Aligned minus final-only gap"), forward, backward, strict=True
    ):
        delta = [b - a for a, b in zip(original, reversed_order, strict=True)]
        values = ", ".join(f"{value:+.5f}" for value in delta)
        print(f"{label}, backward minus forward: {values} "
              f"(mean {mean(delta):+.5f} ± {stdev(delta):.5f} SD).")
