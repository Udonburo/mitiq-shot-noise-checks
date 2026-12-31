"""Sensitivity calculation, not an observed hardware saving. Standard library."""

import csv
from collections import defaultdict
from math import fsum, sqrt

from one_run import ROOT, parse, require, weights


def allocate(coeff, total):
    """Continuous optimum, then integer allocation with a marginal-gain check."""
    sd = fsum(coeff)
    n = [int(total * t / sd) for t in coeff]
    require(min(n) > 1, "This rounding check assumes interior allocations")
    for _ in range(total - sum(n)):
        j = max(range(len(n)), key=lambda i: coeff[i] ** 2 / (n[i] * (n[i] + 1)))
        n[j] += 1
    gain = max(t * t / (m * (m + 1)) for t, m in zip(coeff, n))
    loss = min(t * t / (m * (m - 1)) for t, m in zip(coeff, n))
    require(sum(n) == total and gain <= loss * (1 + 1e-12), "Exchange check failed")
    return sd / sqrt(total), se(coeff, n)


def se(c, n):
    return sqrt(fsum(t * t / m for t, m in zip(c, n, strict=True)))


def model():
    groups = defaultdict(list)
    with (ROOT / "counts.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run"].startswith("sweep-"):
                groups[row["run"]].append(row)
    a, b = weights(8, 2), weights(8, 3)
    hits, total = defaultdict(int), defaultdict(int)
    allocations = {}
    for j in range(10, 30):
        layers, d, obs = parse(groups[f"sweep-{j}"])
        require(layers == 8 and d == (2 if j < 20 else 3), "Wrong sweep")
        n = {k: m for k, (h, m) in obs.items()}
        require(
            n.keys() == weights(8, d).keys() and allocations.setdefault(d, n) == n,
            "Pattern sets or budgets changed",
        )
        for k, (h, m) in obs.items():
            hits[k] += h
            total[k] += m
    # Pool equal scale vectors under a common, stationary Bernoulli law.
    p = {k: hits[k] / total[k] for k in b}
    sig = {k: sqrt(x * (1 - x)) for k, x in p.items()}
    indep = [abs(float(w[k])) * sig[k] for w in (a, b) for k in w]
    shared = [abs(float(b[k] - a.get(k, 0))) * sig[k] for k in b]
    sep_n = [allocations[d][k] for d in (2, 3) for k in weights(8, d)]
    sh_n = [allocations[3][k] for k in b]
    B = sum(sh_n)
    require(B == 999972 and sum(sep_n) == 1999966, "Unexpected budget")
    x, x_int = allocate(indep, B)
    y, y_int = allocate(shared, B)
    sep = se(indep, sep_n)
    share = se(shared, sh_n)
    # Equal budget with fixed proportions is continuous rescaling only.
    base = sep * sqrt(sum(sep_n) / B)
    return {
        "budget": B,
        "sep_planned": sep,
        "shared_planned": share,
        "sep_rescaled": base,
        "sep_opt": x,
        "sep_integer": x_int,
        "shared_opt": y,
        "shared_integer": y_int,
        "ratio_fixed": (base / share) ** 2,
        "ratio_tuned": (x / share) ** 2,
        "ratio_both": (x / y) ** 2,
    }


if __name__ == "__main__":
    r = model()
    print("MODEL ONLY. Cubic minus quadratic. Pooled event probabilities.")
    print("Same total shots per design:", r["budget"])
    for name in [
        "sep_rescaled",
        "sep_opt",
        "sep_integer",
        "shared_planned",
        "shared_opt",
        "shared_integer",
    ]:
        print(f"{name:>18}  SE {r[name]:.10f}")
    print("Implied shot ratios for equal SE (independent / shared, continuous)")
    for name in ["ratio_fixed", "ratio_tuned", "ratio_both"]:
        print(f"{name:>18}  {r[name]:.6f}")
    print("Assumes independent shots, stationary probabilities and equal shot cost.")
    print("Exact probabilities are unknown. Allocations here use a plug-in model.")
