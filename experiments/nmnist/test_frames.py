# SPDX-License-Identifier: MIT OR Apache-2.0
"""Independent byte-level fixtures for N-MNIST event decoding."""

import unittest

from generate_traces import frames


class FramesTest(unittest.TestCase):
    def test_polarities_counts_and_bin_boundaries(self):
        # Timestamps 19,999, 20,000, 319,999 and 320,000 µs.
        signal = frames(
            bytes.fromhex(
                "02 03 00 4e 1f  02 03 00 4e 1f  02 03 80 4e 20 "
                "04 05 04 e1 ff  04 05 84 e2 00"
            )
        )
        self.assertEqual(tuple(signal.shape), (16, 2, 34, 34))
        self.assertEqual(signal[0, 0, 3, 2].item(), 2)
        self.assertEqual(signal[1, 1, 3, 2].item(), 1)
        self.assertEqual(signal[15, 0, 5, 4].item(), 1)
        self.assertEqual(signal.sum().item(), 4)

    def test_overflow_markers_shift_subsequent_events_and_are_discarded(self):
        # Two markers add 16,384 µs to the final raw timestamp of 3,616.
        signal = frames(
            bytes.fromhex(
                "02 03 00 0e 20  00 f0 00 00 00  00 f0 00 00 00  02 03 80 0e 20"
            )
        )
        self.assertEqual(signal[0, 0, 3, 2].item(), 1)
        self.assertEqual(signal[1, 1, 3, 2].item(), 1)
        self.assertEqual(signal.sum().item(), 2)
