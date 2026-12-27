# SPDX-License-Identifier: MIT OR Apache-2.0
"""Check assignment identity before a replay can contribute to the null."""

import unittest

from replay_validation import replay_assignment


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
