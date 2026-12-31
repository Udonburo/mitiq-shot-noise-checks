"""Check all 165 possible single-row deletions for the first cubic record."""

import csv
import sys
from collections import Counter

from one_run import ROOT, parse, require, summarize, weights


def run():
    with (ROOT / "first_cubic.csv").open(encoding="utf-8", newline="") as f:
        L, D, block = parse(csv.DictReader(f))
    require((L, D, len(block)) == (8, 3, 165), "Expected the first cubic example")
    degrees = range(D + 1)
    complete = [summarize(L, d, block) for d in degrees]
    require(all(r["status"] == "ok" for r in complete), "Need estimable baseline")
    hits = Counter()
    report = []
    for v in sorted(block):
        changed = block.copy()
        del changed[v]
        row = []
        for d in degrees:
            res = summarize(L, d, changed)
            if v in weights(L, d):
                require(
                    res == {"status": "missing", "missing": [v]},
                    "Missing scale not flagged",
                )
                row.append("missing")
            else:
                require(res == complete[d], "Unaffected estimate or SE changed")
                row.append("unchanged")
        k = row.count("unchanged")
        require(
            row == ["unchanged"] * k + ["missing"] * (4 - k),
            "Unexpected degree support",
        )
        hits[k] += 1
        report.append([" ".join(map(str, v)), *row])
    require(dict(hits) == {0: 1, 1: 8, 2: 36, 3: 120}, "Unexpected support counts")
    return hits, [["removed_scales", "raw", "linear", "quadratic", "cubic"], *report]


if __name__ == "__main__":
    hits, table = run()
    if sys.argv[1:] == ["--csv"]:
        csv.writer(sys.stdout, lineterminator="\n").writerows(table)
    else:
        with (ROOT / "drop_one.csv").open(newline="") as f:
            require(
                list(csv.reader(f)) == table, "Deletion table differs from reference"
            )
        for i in range(3, -1, -1):
            print(
                f"{hits[i]:3d} deletions preserve {i} of 4 estimates and their shot-noise SEs."
            )
        print(
            "All 165 single-pattern deletions checked. Each starts with the intact record."
        )
