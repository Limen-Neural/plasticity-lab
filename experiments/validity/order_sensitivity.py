# SPDX-License-Identifier: MIT OR Apache-2.0
"""Report how reversing the MNIST training order changes outcomes."""

from statistics import mean, stdev

from reporting import SEEDS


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
