"""Per-trial shot budgets, changes and one-SE estimates for the UF comparison."""

import csv
from collections import defaultdict
from math import sqrt

from one_run import ROOT, compare, parse, summarize
from uf_zne import cases


def lre_cases():
    groups = defaultdict(list)
    with (ROOT / "counts.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run"].startswith("sweep-"):
                groups[int(row["run"].split("-")[1])].append(row)
    return [parse(groups[i])[2] for i in range(30)]


def trial(L, q, c):
    u, v, w = (summarize(L, d, x) for d, x in ((2, q), (3, c), (2, c)))
    nq, nc = (sum(n for _, n in rows.values()) for rows in (q, c))
    delta, se = compare(L, 3, 2, c)
    return [
        nq + nc,
        nc,
        float(v["value"] - u["value"]),
        float(delta),
        sqrt(u["variance"] + v["variance"]),
        se,
        sqrt(u["variance"]),
        sqrt(w["variance"]),
    ]


def data():
    z = [c for i, d, c, y in cases()]
    lre_rows = lre_cases()
    return {
        key: [trial(L, rows[i + 10], rows[i + 20]) for i in range(10)]
        for key, L, rows in [("one", 1, z), ("eight", 8, lre_rows)]
    }


if __name__ == "__main__":
    import sys

    out = csv.writer(sys.stdout, lineterminator="\n")
    out.writerow(
        [
            "branch",
            "trial",
            "separate_shots",
            "shared_shots",
            "separate_change",
            "shared_change",
            "separate_se",
            "shared_se",
            "original_degree2_se",
            "reused_degree2_se",
        ]
    )
    for key, rows in data().items():
        for i, row in enumerate(rows, 1):
            out.writerow([key, i] + row)
