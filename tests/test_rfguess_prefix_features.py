"""Regression tests for the prefix-only RFGuess feature extraction.

The old code called seg_offset(pw, i) on the complete password while training
and scoring, which leaked the type of the next (unseen) character.  Features
at position i must depend only on the already-generated prefix pw[:i].
"""
from __future__ import annotations

import sys
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src" / "models" / "rfguess"))

import rfguess as R  # noqa: E402


class PrefixFeatureLeakTests(unittest.TestCase):
    def test_prefix_features_only_use_the_generated_prefix(self):
        for password in ("abc123", "Ab1!xyz", "111aaa", "qwerty", "x", "aa11AA"):
            for position in range(len(password) + 1):
                self.assertEqual(
                    R.prefix_features(password, position),
                    R.prefix_features(password[:position], position),
                    f"future character leaked for {password!r} at position {position}",
                )

    def test_prefix_seg_offset_is_prefix_only(self):
        # "abc123": positions 0,1,2 are the "abc" segment; position 3 starts a
        # new numeric segment.  Before the fix seg_offset("abc123", 3) was 0.
        self.assertEqual(R.prefix_seg_offset("abc123", 3), 3)
        self.assertEqual(R.prefix_seg_offset("abc123", 4), 1)
        self.assertEqual(R.prefix_seg_offset("abc123", 6), 3)


if __name__ == "__main__":
    unittest.main()
