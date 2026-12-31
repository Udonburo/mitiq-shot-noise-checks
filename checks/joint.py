"""Two synthetic ZNE records with identical single-qubit marginals.

Each record has three independent batches at scales 1, 2, 3. The histogram
is deliberately identical at each scale. Equal counts do not imply reuse.
"""

from fractions import Fraction as F
from math import sqrt

from one_run import require

HIST = {
    "A": {"00": 520, "01": 80, "10": 80, "11": 320},
    "B": {"00": 220, "01": 380, "10": 380, "11": 20},
}
W = (3, -3, 1)


def batch(counts):
    n = sum(counts.values())
    require(
        n == 1000
        and all(
            sum(h for bits, h in counts.items() if bits[j] == "0") == 600
            for j in (0, 1)
        ),
        "Unexpected marginals",
    )
    # The shot-wise score ZI + IZ is +2, 0, 0, -2 for 00, 01, 10, 11.
    mu = F(2 * (counts["00"] - counts["11"]), n)
    mean_square = F(4 * (counts["00"] + counts["11"]), n)
    return mu, (mean_square - mu**2) / (n - 1)


def examples():
    ans = {}
    for key, h in HIST.items():
        mu, v = batch(h)
        ans[key] = (float(mu * sum(W)), sqrt(sum(w * w for w in W) * v))
    require(ans["A"][0] == ans["B"][0] == 0.4, "Expected identical means")
    require(ans["A"][1] == 2 * ans["B"][1], "Expected twofold SE ratio")
    return ans


if __name__ == "__main__":
    for name, (m, e) in examples().items():
        print(name, HIST[name], f"  Richardson {m:.3f} +/- {e:.6f} (1 estimated SE)")
