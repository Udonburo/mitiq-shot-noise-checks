"""One-record shot-noise check for binary, unit-multiplier LRE data.
Python >=3.10. Does not load other trials, their printed estimates or a simulator.
The included records are extracted from one public simulation notebook.
"""

import argparse
import csv
import math
from fractions import Fraction as F
from functools import lru_cache
from itertools import combinations_with_replacement
from pathlib import Path

ROOT = Path(__file__).resolve().parent
FIELDS = ("layers", "degree", "scales", "shots", "all_zero")


def require(test, msg):
    if not test:
        raise ValueError(msg)


def binom(x, k):
    return math.prod((F(x) - i) / (i + 1) for i in range(k))


@lru_cache(None)
def weights(layers, degree):
    """Simplex weights for the notebook's scale factors 1, 3, 5, 7."""
    require(1 <= layers <= 8 and 0 <= degree <= 3, "Unsupported design")
    ans = {}
    for order in range(degree + 1):
        for idx in combinations_with_replacement(range(layers), order):
            alpha = tuple(idx.count(i) for i in range(layers))
            scales = tuple(1 + 2 * a for a in alpha)
            ans[scales] = binom(degree + F(layers, 2), degree - order) * math.prod(
                binom(F(-1, 2), j) for j in alpha
            )
    require(sum(ans.values()) == 1, "Weight normalization failed")
    return ans


def parse(rows):
    block = {}
    design = None
    for r in rows:
        dims = int(r["layers"]), int(r["degree"])
        if design is None:
            design = dims
        require(dims == design, "Mixed designs")
        v = tuple(map(int, r["scales"].split()))
        require(v in weights(*dims), "Pattern outside this design")
        require(v not in block, "Duplicate pattern")
        n, h = int(r["shots"]), int(r["all_zero"])
        require(0 <= h <= n and n > 0, "Invalid event count or shots")
        block[v] = h, n
    require(design is not None, "Empty input")
    return design[0], design[1], block


def summarize(L, d, block):
    """Estimated sampling variance assumes independent shots and patterns."""
    w = weights(L, d)
    missing = sorted(w.keys() - block.keys())
    if missing:
        return {"status": "missing", "missing": missing}
    point = sum(a * F(*block[v]) for v, a in w.items())
    if any(block[v][1] < 2 for v in w):
        return {"status": "point only", "value": point}
    terms, boundary = {}, []
    for v, a in w.items():
        h, n = block[v]
        p = F(h, n)
        if h in (0, n):
            boundary.append(v)
        terms[v] = a * a * p * (1 - p) / (n - 1)
    return {
        "status": "boundary" if boundary else "ok",
        "value": point,
        "variance": sum(terms.values()),
        "terms": terms,
        "boundary": boundary,
    }


def compare(L, high, low, block):
    a, b = weights(L, high), weights(L, low)
    u, v = summarize(L, high, block), summarize(L, low, block)
    require("variance" in u and "variance" in v, "Insufficient data for paired SE")
    total = F(0)
    cov = F(0)
    for k in a.keys() | b.keys():
        h, n = block[k]
        p = F(h, n)
        var = p * (1 - p) / (n - 1)
        total += (a.get(k, 0) - b.get(k, 0)) ** 2 * var
        cov += a.get(k, 0) * b.get(k, 0) * var
    require(total == u["variance"] + v["variance"] - 2 * cov, "Covariance check failed")
    return u["value"] - v["value"], math.sqrt(total)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "record", nargs="?", type=Path, default=ROOT / "first_cubic.csv"
    )
    parser.add_argument(
        "--mask", action="store_true", help="hide one maximal-order row"
    )
    args = parser.parse_args()
    with args.record.open(encoding="utf-8", newline="") as fp:
        L, D, block = parse(csv.DictReader(fp))
    if args.mask:
        v = (1 + 2 * D,) + (1,) * (L - 1)
        require(v in block, "The selected row is already absent")
        del block[v]
        print("Deliberately removed scale vector", v)
    print(
        f"{len(block)} recorded patterns / {sum(n for h, n in block.values()):,} shots"
    )
    for d in range(D + 1):
        t = summarize(L, d, block)
        if t["status"] == "missing":
            print(f"d={d} unavailable, missing {t['missing']}")
        elif t["status"] == "point only":
            print(f"d={d} {float(t['value']):.8f}  SE unavailable, single-shot pattern")
        else:
            print(
                f"d={d} {float(t['value']):.8f}  shot-noise SE {math.sqrt(t['variance']):.8f}"
            )
            if t["boundary"]:
                print(
                    "Boundary counts present. A zero variance contribution does not establish certainty."
                )
    if D >= 2 and "variance" in summarize(L, D, block):
        delta, se = compare(L, D, D - 1, block)
        print(f"d={D} minus d={D - 1}  {float(delta):+.8f}  paired SE {se:.8f}")
    print(
        "Assumes independent binary shots at fixed probabilities across separate patterns."
    )
    print("Excludes bias, calibration uncertainty and drift.")


if __name__ == "__main__":
    main()
