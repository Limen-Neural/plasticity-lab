# SPDX-License-Identifier: MIT OR Apache-2.0
"""Validate payouts against the locked reward assignments and anchors."""

def require(condition, message):
    if not condition:
        raise ValueError(message)


def check_schedule(row, train, assignment, timing):
    condition = row["condition"]
    schedule = row["reward_schedule"]
    if condition == "untrained":
        require(not schedule, "untrained reward schedule")
        return
    check_rewards(condition, schedule, train, assignment)
    check_timing(condition, schedule, train, timing)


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


def check_timing(condition, schedule, train, timing):
    plan, ticks = timing
    anchors = {event["id"]: event["tick"] for event in plan.get("reward_events", [])}
    shift = plan["shift_ticks"] if condition == "shifted" else 0
    require([(e["id"], e["tick"]) for e in schedule] ==
            [(s["id"], anchors.get(s["id"], ticks) + plan["delay_ticks"] - shift)
             for s in train], "incorrect reward timing or ID")
