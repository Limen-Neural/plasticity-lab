# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check assignment identity before a replay can contribute to the null."""

import unittest

from replay_validation import replay_assignment, validate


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
