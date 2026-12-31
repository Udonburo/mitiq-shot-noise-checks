"""Quick offline demonstration. Python 3.10+, no installed packages needed."""

import contextlib
import csv
from fractions import Fraction as F
from io import StringIO
from math import sqrt
from statistics import mean

import joint
import uf_zne
from one_run import ROOT, require

import verify


def replay_zne():
    with (ROOT / "zne.csv").open(newline="") as f:
        c = list(csv.DictReader(f))
    require(sorted(int(r["scale"]) for r in c) == [1, 2, 3], "Scale set incomplete")
    c.sort(key=lambda row: int(row["scale"]))
    p = [F(int(r["hits"]), int(r["shots"])) for r in c]
    require(all(0 < x < 1 for x in p), "This example expects interior counts")
    v = [x * (1 - x) / (int(r["shots"]) - 1) for r, x in zip(c, p)]
    a = [3, -3, 1]
    b = [F(4, 3), F(1, 3), F(-2, 3)]

    def stats(w):
        return float(sum(x * z for x, z in zip(w, p))), sqrt(
            sum(x * x * z for x, z in zip(w, v))
        )

    return [stats(w) for w in (a, b, [x - y for x, y in zip(a, b)])]


def main():
    print("ZNE   |  Synthetic counts, same marginals, 3,000 shots each")
    for k, (z, se) in joint.examples().items():
        print(f"  Record {k}       {z:.3f} +/- {se:.3f}   (one shot-noise SE)")
    print()
    print("UF    |  Simulated cubic minus quadratic, ten trials per design")
    print("                        Separate runs          Reuse cubic")
    _err, (n, m), a, b, k = uf_zne.check()
    require(k == 10, "Unexpected univariate comparison")
    with contextlib.redirect_stdout(StringIO()):
        rows = verify.replay()
    require(
        all(row["shared_se"] < row["separate_se"] for row in rows),
        "Unexpected LRE comparison",
    )
    print(f"  Richardson      {n:>10,}   {a:.5f} SE  {m:>9,}   {b:.5f} SE")
    print(
        f"  LRE             {rows[0]['separate_shots']:>10,}   {mean(row['separate_se'] for row in rows):.5f} SE  {rows[0]['shared_shots']:>9,}   {mean(row['shared_se'] for row in rows):.5f} SE"
    )
    print("  Shots per comparison and mean estimated SE of the difference.")
    print("  LRE degree 2 alone has higher SE when reused (0.0244 to 0.0276).")
    print("  Conditional on the circuits. Excludes drift and bias.")


if __name__ == "__main__":
    main()
