"""The error bar in Mitiq's quantum scars tutorial takes one square root too many.

https://mitiq.readthedocs.io/en/stable/examples/quantum_simulation_scars_ibmq.html
(Mitiq 1.2.0). The function LinearFit computes the residual standard error, RSE, which
is already a standard deviation, and then takes its square root again:

    RSE = np.sqrt(RSS/(len(e_i) - 2))
    ystd = np.sqrt(RSE)          # should be ystd = RSE

This script repeats a straight-line fit on made-up data with a known spread and compares
both versions with the spread that actually occurs. Standard library only, a few seconds.
"""

import random
from math import sqrt
from statistics import mean, stdev

SCALES = (1.0, 1.25, 1.5)  # noise scale factors in the tutorial
SHOTS = 8192  # shots per scale factor in the tutorial
PRINTED = 0.026  # SE(b0) on the tutorial page for the reviewed example


def leverage(x):
    """SE of the intercept for unit noise. Same expression as in the tutorial."""
    xbar = mean(x)
    return sqrt(1 / len(x) + xbar**2 / sum((v - xbar) ** 2 for v in x))


def fit(x, y):
    xbar, ybar = mean(x), mean(y)
    slope = sum((a - xbar) * (b - ybar) for a, b in zip(x, y)) / sum(
        (a - xbar) ** 2 for a in x
    )
    intercept = ybar - slope * xbar
    rss = sum((b - intercept - slope * a) ** 2 for a, b in zip(x, y))
    rse = sqrt(rss / (len(x) - 2))
    return intercept, sqrt(rse) * leverage(x), rse * leverage(x)


def repeats(sigma, shots=50, runs=4000):
    rng = random.Random(f"spread {sigma}")
    x = [s for s in SCALES for _ in range(shots)]
    rows = [fit(x, [0.3 - 0.1 * a + rng.gauss(0, sigma) for a in x]) for _ in range(runs)]
    return stdev(r[0] for r in rows), mean(r[1] for r in rows), mean(r[2] for r in rows)


def corrected(printed):
    """Undo the extra square root in a printed SE: sqrt(RSE)*k -> RSE*k."""
    k = leverage([s for s in SCALES for _ in range(SHOTS)])
    return printed**2 / k


if __name__ == "__main__":
    print("Spread of single shots   actual SE   tutorial formula   one square root")
    for sigma in (0.11, 0.44, 1.76):
        actual, tutorial, fixed = repeats(sigma)
        print(f"{sigma:12.2f} {actual:20.4f} {tutorial:15.4f} {fixed:17.4f}")
    low, mid, high = (corrected(PRINTED + d) for d in (-0.0005, 0, 0.0005))
    print(f"\nThe tutorial page prints SE(b0) = {PRINTED}.")
    print(f"With one square root it would be {mid:.3f} ({low:.4f} to {high:.4f} given rounding).")
    print(f"The rounded example SE is about {PRINTED / mid:.1f} times the inferred OLS SE.")
