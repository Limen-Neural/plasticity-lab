# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check assignment identity before a replay can contribute to the null."""

import gzip
import json
import tempfile
import unittest
from pathlib import Path

from replay_validation import replay_assignment, validate, verified_rows


class AssignmentIdentityTests(unittest.TestCase):
    def test_named_control_cannot_fill_permutation_slot(self):
        with self.assertRaisesRegex(ValueError, "named condition"):
            replay_assignment({"condition": "reversed", "assignment_index": 0}, [[1, -1]])

    def test_permutation_requires_a_valid_index(self):
        for index in (None, True, -1, 1, "0"):
            with self.subTest(index=index), self.assertRaisesRegex(ValueError, "assignment index"):
                replay_assignment({"condition": "permutation", "assignment_index": index}, [[1, -1]])

    def test_valid_permutation_resolves_locked_rewards(self):
        row = {"condition": "permutation", "assignment_index": 0}
        self.assertEqual(replay_assignment(row, [[1, -1]]), (0, [1, -1]))


class SeedIdentityTests(unittest.TestCase):
    def test_seed_alias_cannot_bypass_pairing(self):
        plan = {"seeds": ["7"]}
        pin = {"ticks": 1}
        inputs = ([], [], "fixture", plan, pin)
        row = {
            "condition": "untrained", "seed": "7", "outputs": [], "pin": pin,
            "plan": plan, "training_ids": [], "frozen_state_preserved": True,
            "frozen_ticks_checked": 0, "reward_schedule": [],
            "initial_state_sha256": "initial", "evaluation_seed": "7",
            "evaluation_rng_after": "after",
        }
        markers = {}
        self.assertEqual(validate(row, inputs, None, markers), 7)
        self.assertEqual(markers[7, "initial_state_sha256"], "initial")
        for alias in ("07", "+7", 7, "8"):
            with self.subTest(alias=alias), self.assertRaisesRegex(ValueError, "canonical seed"):
                validate(row | {"seed": alias, "initial_state_sha256": "different"},
                         inputs, None, markers)


class SpikePayloadTests(unittest.TestCase):
    def test_verified_rows_rejects_malformed_evaluation_payload(self):
        plan = {"seeds": ["7"]}
        pin = {"ticks": 1}
        negative = {
            "id": "negative", "split": "held_out", "label": 0, "input_count": 1,
            "ticks": 1, "spike_ticks": [0], "spike_count": 1,
            "silent": False, "saturated": True,
        }
        positive = negative | {
            "id": "positive", "label": 1, "spike_ticks": [], "spike_count": 0,
            "silent": True, "saturated": False,
        }
        inputs = ([], [("negative", "held_out", 0, 1), ("positive", "held_out", 1, 1)],
                  "fixture", plan, pin)
        row = {
            "condition": "untrained", "seed": "7", "pin": pin, "plan": plan,
            "training_ids": [], "frozen_state_preserved": True,
            "frozen_ticks_checked": 2, "reward_schedule": [],
            "initial_state_sha256": "initial", "evaluation_seed": "7",
            "evaluation_rng_after": "after",
        }
        cases = (
            {"spike_count": 2},
            {"spike_ticks": [0, 0], "spike_count": 2},
            {"spike_ticks": [1]},
            {"spike_ticks": [-1]},
            {"spike_ticks": [True]},
            {"spike_ticks": None},
            {"spike_count": False},
            {"silent": False},
            {"saturated": True},
            {"ticks": 2},
        )
        with tempfile.TemporaryDirectory() as scratch:
            base = Path(scratch) / "fixture"
            path = Path(f"{base}.replay.jsonl.gz")

            def write(output):
                with gzip.open(path, "wt") as stream:
                    json.dump(row | {"outputs": [negative, output]}, stream)

            write(positive)
            self.assertEqual(next(verified_rows(base, [], inputs))[2]["outputs"],
                             [negative, positive])
            for change in cases:
                with self.subTest(change=change):
                    write(positive | change)
                    with self.assertRaisesRegex(ValueError, "positive: evaluation spike payload"):
                        next(verified_rows(base, [], inputs))


class LockedReplayTests(unittest.TestCase):
    def test_shuffle_rejects_an_alternative_balanced_schedule(self):
        from reward_schedule import check_locked_shuffle, check_rewards, SHUFFLE_SCHEDULES

        base, seed = "ring-forward", "7"
        signs = SHUFFLE_SCHEDULES[base][seed]
        expected = [1 if sign == "+" else -1 for sign in signs]
        train = [{"label": label} for label in (0, 1, 0, 1)]
        for rewards in (expected, [-reward for reward in expected]):
            schedule = [{"reward": reward} for reward in rewards]
            row = {"condition": "shuffled", "seed": seed, "reward_schedule": schedule}
            check_rewards("shuffled", schedule, train, None)
            if rewards == expected:
                check_locked_shuffle(row, base)
            else:
                with self.assertRaisesRegex(ValueError, "differs from locked replay"):
                    check_locked_shuffle(row, base)

    def test_training_output_cannot_be_relabelled_as_held_out(self):
        from replay_validation import evaluation_outputs

        train = [{"id": "training"}]
        prefix = {"id": "training", "split": "train"}
        held = {"id": "evaluation", "split": "held_out"}
        row = {"condition": "aligned", "outputs": [prefix, held]}
        self.assertEqual(evaluation_outputs(row, train), [held])
        row["outputs"][0] = prefix | {"split": "held_out", "label": 9}
        with self.assertRaisesRegex(ValueError, "training output IDs or splits"):
            evaluation_outputs(row, train)
