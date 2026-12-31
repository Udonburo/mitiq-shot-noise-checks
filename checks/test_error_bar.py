"""Checks for error_bar.py. Needs the packages in requirements.txt."""

import sys
import unittest
from pathlib import Path

import numpy as np
from check_zne import circuits, probability
from mitiq.zne import execute_with_zne
from mitiq.zne.inference import ExpFactory, LinearFactory, RichardsonFactory

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from error_bar import change, error_bar, weights  # noqa: E402

SCALES = [1, 2, 3]


def run(circuit, factory, shots, rng, exact=None):
    """An ordinary Mitiq call with an executor that returns a plain number."""

    def executor(folded):
        p = probability(folded)
        if exact is not None:
            exact.append(p)
        return rng.binomial(shots, p) / shots

    return execute_with_zne(circuit, executor, factory=factory)


class ErrorBar(unittest.TestCase):
    def test_value_matches_mitiq(self):
        rng = np.random.default_rng(3)
        for circuit in circuits().values():
            for kind in (RichardsonFactory, LinearFactory):
                factory = kind(SCALES)
                value = run(circuit, factory, 1000, rng)
                self.assertAlmostEqual(
                    error_bar(factory, 1000, outcomes=(0, 1))[0], value, places=12
                )

    def test_spread(self):
        rng = np.random.default_rng(5)
        for circuit in circuits().values():
            exact = []
            run(circuit, RichardsonFactory(SCALES), 1000, rng, exact)
            samples = rng.binomial(1000, exact, size=(20_000, 3)) / 1000
            results = []
            for values in samples[:4000]:
                factory = RichardsonFactory(SCALES)
                for scale, y in zip(SCALES, values):
                    factory.push({"scale_factor": scale}, y)
                results.append(
                    (
                        error_bar(factory, 1000, outcomes=(0, 1))[1],
                        change(factory, 1000, outcomes=(0, 1))[1],
                    )
                )
            predicted = np.sqrt(np.mean(np.square(results), axis=0))
            fits = np.stack(
                (weights(SCALES, 2), weights(SCALES, 2) - weights(SCALES, 1))
            )
            actual = (samples @ fits.T).std(axis=0, ddof=1)
            np.testing.assert_allclose(predicted / actual, 1, atol=0.03)

    def test_other_inputs(self):
        zero_one, plus_minus = RichardsonFactory(SCALES), RichardsonFactory(SCALES)
        p = np.array([0.8, 0.7, 0.6])
        for scale, y in zip(SCALES, p):
            zero_one.push({"scale_factor": scale}, y)
            plus_minus.push({"scale_factor": scale}, 2 * y - 1)
        error = error_bar(zero_one, 1000, outcomes=(0, 1))[1]
        self.assertAlmostEqual(error_bar(plus_minus, 1000, (-1, 1))[1], 2 * error)
        known = np.sqrt(p * (1 - p) / 999)
        self.assertAlmostEqual(error_bar(zero_one, errors=known)[1], error)
        uneven = error_bar(zero_one, shots=[4000, 1000, 1000], outcomes=(0, 1))[1]
        self.assertLess(uneven, error)

    def test_refuses_what_it_cannot_do(self):
        factory, other = RichardsonFactory(SCALES), ExpFactory(SCALES)
        for scale, y in zip(SCALES, (0.8, 0.7, 0.6)):
            factory.push({"scale_factor": scale}, y)
            other.push({"scale_factor": scale}, y)
        with self.assertRaises(ValueError):
            error_bar(factory)
        with self.assertRaises(ValueError):
            error_bar(factory, shots=1, outcomes=(0, 1))
        with self.assertRaises(ValueError):
            error_bar(factory, shots=1000, outcomes=(0, 0.5))
        with self.assertRaises(TypeError):
            error_bar(other, shots=1000)


if __name__ == "__main__":
    unittest.main(verbosity=2)
