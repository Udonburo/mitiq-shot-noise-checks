"""Regression tests for requests a scalar-only fit cannot disambiguate."""

import sys
import unittest
from pathlib import Path

import numpy as np
from mitiq.zne.inference import ExpFactory, LinearFactory, RichardsonFactory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from error_bar import change, error_bar, weights  # noqa: E402


def pushed(ys=(0.8, 0.7, 0.6), cls=RichardsonFactory, x=(1, 2, 3)):
    f = cls(list(x))
    for s, y in zip(x, ys, strict=True):
        f.push({"scale_factor": s}, y)
    return f


class Inputs(unittest.TestCase):
    def test_same_mean_different_outcomes(self):
        f = pushed((0.0, 0.0, 0.0))
        with self.assertRaises(ValueError):
            error_bar(f, shots=1000)
        with self.assertWarns(RuntimeWarning):
            self.assertEqual(error_bar(f, 1000, (0, 1))[1], 0)
        self.assertAlmostEqual(error_bar(f, 1000, (-1, 1))[1], np.sqrt(19 / 999))

    def test_ambiguous_invalid_inputs(self):
        f = pushed()
        for n in [1, 2.4, np.inf, np.nan, True, [1e3, 1e3], [1000], 3]:
            with self.subTest(n=n), self.assertRaises(ValueError):
                error_bar(f, shots=n, outcomes=(0, 1))
        for support in [(0, 0), (1, 0), (0, np.nan), (0, 1, 2)]:
            with self.subTest(support=support), self.assertRaises(ValueError):
                error_bar(f, shots=1000, outcomes=support)
        for e in [[-1, 0, 0], [1, 1], [np.nan] * 3, [np.inf] * 3]:
            with self.subTest(e=e), self.assertRaises(ValueError):
                error_bar(f, errors=e)
        with self.assertRaises(ValueError):
            error_bar(f, shots=1000, outcomes=(0, 1), errors=[0.1] * 3)
        with self.assertRaises(ValueError):
            error_bar(pushed([0.8, np.nan, 0.6]), shots=1000, outcomes=(0, 1))
        with self.assertRaises(ValueError):
            error_bar(pushed([0.8, 0.7 + 0.1j, 0.6]), shots=1000, outcomes=(0, 1))

    def test_fit_inputs(self):
        for x in [[1, 1, 2], [1, 2, np.inf], [1, -1, 2]]:
            with self.assertRaises(ValueError):
                weights(x, 1)
        with self.assertRaises(TypeError):
            change(pushed(cls=ExpFactory), shots=1000, outcomes=(0, 1))
        for lo, hi in [(1, 1), (2, 1), (1, 3), (1, 5), (1.5, 2), (0, 2)]:
            with self.assertRaises(ValueError):
                change(pushed(), shots=1000, outcomes=(0, 1), low=lo, high=hi)

    def test_known_se_unequal_shots_and_shared_change(self):
        n = np.array([1000, 2000, 4000])
        p = np.array([0.8, 0.7, 0.6])
        f = pushed(p)
        e = np.sqrt(p * (1 - p) / (n - 1))
        d, se = change(f, shots=n, outcomes=(0, 1))
        self.assertAlmostEqual(d, 0.0)
        self.assertAlmostEqual(se, np.linalg.norm(e * np.array([5, -10, 5]) / 3))
        self.assertEqual(change(f, errors=e), (d, se))
        self.assertAlmostEqual(
            error_bar(pushed(p, cls=LinearFactory), errors=e)[0], 0.9
        )


if __name__ == "__main__":
    unittest.main(verbosity=2)
