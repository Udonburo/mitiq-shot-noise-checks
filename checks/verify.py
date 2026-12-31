"""Offline check for the LRE grant examples. Python >=3.10, standard library.
Use python -S verify.py --help for optional source comparisons. GPL-3.0-only.
"""

import argparse
import csv
import hashlib
import math
import statistics
from collections import defaultdict
from fractions import Fraction as F
from pathlib import Path

from check_archive import extract, make
from drop_one import run as deletions
from one_run import ROOT, compare, parse, require, summarize, weights

# Printed Z expectations in the order used by the Braket example.
Z = ("0.6764", "0.6426", "0.6438", "0.5998", "0.5946", "0.6008")
BR_HASH = "7e1c7bc1af1ec9c59fb42cffb7e3375d9191c718da70e60af6f5feed4502aca9"


def braket():
    n = 10000
    # Turn a ±1 mean z into a success count for the +1 outcome.
    counts = {}
    for vec, z in zip(weights(2, 2), Z, strict=True):
        h = (1 + F(z)) * n / 2
        require(h.denominator == 1 and 0 <= h <= n, "Invalid printed mean")
        counts[vec] = (int(h), n)
    y1, y2 = (2 * summarize(2, d, counts)["value"] - 1 for d in (1, 2))
    delta, se = compare(2, 2, 1, counts)
    # The intercept cancels in the difference and the SE doubles.
    require(
        y2 == F("0.698475") and y1 == F("0.709600") and 2 * delta == y2 - y1,
        "Z estimate mismatch",
    )
    require(abs(2 * se - 0.0139124592664) < 1e-12, "Z error mismatch")
    print("Braket simulation. Z means with 10,000 shots each.")
    print(
        f"Linear {float(y1):.6f}, quadratic {float(y2):.6f}, change {float(2 * delta):+.6f} +/- {2 * se:.6f} (1 estimated SE)."
    )


def replay():
    groups = defaultdict(list)
    with (ROOT / "counts.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            k = r.pop("run")
            if k.startswith("sweep-"):
                groups[k].append(r)
    require(len(groups) == 30, "Expected three sets of ten trials")
    out = []
    for i in range(10):
        low_layers, d, q = parse(groups[f"sweep-{i + 10:02}"])
        m, e, c = parse(groups[f"sweep-{i + 20:02}"])
        require(
            (low_layers, d, m, e) == (8, 2, 8, 3)
            and q.keys() == weights(8, 2).keys()
            and c.keys() == weights(8, 3).keys()
            and q.keys() < c.keys(),
            "Design mismatch",
        )
        nq, nc = [sum(n for _, n in rows.values()) for rows in (q, c)]
        require((nq, nc) == (999994, 999972), "Unexpected budget")
        low = summarize(8, 2, q)
        high = summarize(8, 3, c)
        reused = summarize(8, 2, c)
        change, paired_se = compare(8, 3, 2, c)
        low_change, low_se = compare(8, 2, 1, c)
        require(change == high["value"] - reused["value"], "Change mismatch")
        # q and c were acquired separately, even for matching scale vectors.
        unpaired_se = math.sqrt(low["variance"] + high["variance"])
        out.append(
            {
                "trial": i + 1,
                "separate_shots": nq + nc,
                "shared_shots": nc,
                "separate_difference": float(high["value"] - low["value"]),
                "separate_se": unpaired_se,
                "shared_difference": float(change),
                "shared_se": paired_se,
                "quadratic_se_original": math.sqrt(low["variance"]),
                "quadratic_se_reused": math.sqrt(reused["variance"]),
                "shared_2_minus_1": float(low_change),
                "shared_2_minus_1_se": low_se,
            }
        )
    print("UF simulation. Degree 3 minus degree 2, independent vs shared records.")
    for kind in ["separate", "shared"]:
        se = statistics.mean(r[kind + "_se"] for r in out)
        sd = statistics.stdev(r[kind + "_difference"] for r in out)
        print(
            f"{kind:>8}  {out[0][kind + '_shots']:,} shots/trial   mean estimated SE {se:.6f}   sample SD across trials {sd:.6f}"
        )
    print(
        "Degree 2 alone, mean estimated SE:",
        *(
            round(statistics.mean(r["quadratic_se_" + k] for r in out), 6)
            for k in ["original", "reused"]
        ),
    )
    print(
        "Shared comparison has lower estimated SE in",
        sum(r["shared_se"] < r["separate_se"] for r in out),
        "of 10 cases.",
    )
    return out


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--uf", type=Path, help="original, unmodified UF .ipynb")
    p.add_argument("--braket", type=Path, help="original, unmodified Braket .ipynb")
    p.add_argument(
        "--csv", type=Path, help="new, non-existing output path for per-trial data"
    )
    args = p.parse_args()
    csvs = [(ROOT / item).read_bytes() for item in ["counts.csv", "references.csv"]]
    if args.uf:
        require(extract(args.uf) == tuple(csvs), "UF input tables differ from source")
        print("Pinned UF notebook and all input rows match.")
    if args.braket:
        b = args.braket.read_bytes()
        require(
            hashlib.sha256(b).hexdigest() == BR_HASH,
            "Expected the pinned Braket notebook",
        )
        import json

        cell = json.loads(b)["cells"]
        src = "".join(cell[35]["source"])
        printed = "".join(cell[36]["outputs"][0]["text"])
        require(
            "braket_measurement_executor(qd, 10000," in src
            and "[[" + "], [".join("(" + z + "+0j)" for z in Z) + "]]" in printed
            and "0.6984750000000004" in printed,
            "Braket data mismatch",
        )
        print("Pinned Braket notebook, shot setting and six Z means match.")
    tables = make(*csvs)
    require(
        tables["first_cubic.csv"] == (ROOT / "first_cubic.csv").read_bytes(),
        "First cubic mismatch",
    )
    hits, _ = deletions()
    print(
        "Single deletions with three, two, one, no estimates left:",
        [hits[k] for k in (3, 2, 1, 0)],
    )
    rows = replay()
    if args.csv:
        with args.csv.open("x", newline="", encoding="utf-8") as fp:
            writer = csv.DictWriter(fp, fieldnames=list(rows[0]), lineterminator="\n")
            writer.writeheader()
            writer.writerows(rows)
    braket()
    print("Finished. Conditional sampling error only. No backend calls.")


if __name__ == "__main__":
    main()
