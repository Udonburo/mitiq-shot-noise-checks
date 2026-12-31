"""Recreate every retained trial from one pinned public .ipynb or bundled numeric CSVs."""

import argparse
import csv
import hashlib
import io
import json
import re
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations_with_replacement
from math import prod, sqrt
from pathlib import Path
from statistics import mean, pstdev, stdev

from one_run import FIELDS, ROOT, compare, parse, require, summarize, weights

SOURCE = "2528e21c38cf510f774e7684c5b84845d2305d3b388a2f68e82268614abbfd5a"
DESIGNS = {
    "sweep": ("addressed-channels", 30, 8),
    "chunked": ("isolated-roman", 1, 3),
    "random": ("early-scheduling", 50, 4),
}


def csvfile(names, rows):
    f = io.StringIO()
    writer = csv.writer(f, lineterminator="\n")
    writer.writerow(names)
    writer.writerows(rows)
    return f.getvalue().encode()


def extract(path):
    """Read JSON output only. No code execution or pickle loading."""
    raw = Path(path).read_bytes()
    require(
        hashlib.sha256(raw).hexdigest() == SOURCE, "Expected original notebook bytes"
    )
    cells = json.loads(raw)["cells"]
    lookup = {c["id"]: c for c in cells if "id" in c}
    require(
        "np.std(aggregated_data[key][x_value])" in "".join(cells[67]["source"]),
        "Recheck the reference SD convention",
    )
    rows, refs = [], []
    for key, (cell, count, L) in DESIGNS.items():
        out = "".join(
            "".join(o["text"])
            for o in lookup[cell]["outputs"]
            if o["output_type"] == "stream"
        )
        trials = out.split("Trial number ")[1:]
        require(len(trials) == count, "Unexpected number of trials")
        for j, trial in enumerate(trials):
            d = j // 10 + 1 if key == "sweep" else 2
            run = f"{key}-{j:02}"
            blocks = trial.split("Start running circuits.")
            require(len(blocks) == 3, "Expected one ZNE and one LRE branch")
            log = blocks[-1]
            (label,) = re.findall(r"Layerwise ZNE expectation value: (\S+)", log)
            refs.append([run, label])
            entries = re.findall(
                r"Executing circuit with shots = (\d+)\s+Noise scaled value with scale factors \(([^)]+)\) is: (\S+)",
                log,
            )
            require(len(entries) == len(weights(L, d)), "Unexpected number of rows")
            for ns, scales, ps in entries:
                n, p = int(ns), float(ps)
                h = round(n * p)
                require(
                    n > 1 and 0 <= h <= n and h / n == p,
                    "Frequency does not match integer counts",
                )
                rows.append([run, L, d, scales.replace(",", ""), n, h])
    return csvfile(("run", *FIELDS), rows), csvfile(("run", "printed"), refs)


def check_moments(L, d):
    w = weights(L, d)
    for k in range(d + 1):
        for idx in combinations_with_replacement(range(L), k):
            z = sum(a * prod(v[i] for i in idx) for v, a in w.items())
            require(z == int(k == 0), "Multivariate interpolation condition failed")


def make(data, refs):
    runs = defaultdict(list)
    for r in csv.DictReader(io.StringIO(data.decode())):
        runs[r.pop("run")].append(r)
    require(
        set(runs)
        == {f"{key}-{i:02}" for key, (_, m, L) in DESIGNS.items() for i in range(m)},
        "Unexpected run IDs",
    )
    trial_info = {}
    checked = set()
    for name, rows in runs.items():
        L, d, b = parse(rows)
        if (L, d) not in checked:
            check_moments(L, d)
            checked.add((L, d))
        t = summarize(L, d, b)
        require(t["status"] == "ok", "Unexpected incomplete or boundary record")
        trial_info[name] = (
            L,
            d,
            t["value"],
            sqrt(t["variance"]),
            len(b),
            sum(n for _, n in b.values()),
        )
    # Only after all estimates are frozen do we read the independently logged scalars.
    labels = {
        r["run"]: F(r["printed"]) for r in csv.DictReader(io.StringIO(refs.decode()))
    }
    require(labels.keys() == runs.keys(), "Missing references")
    tab = []
    for name, (L, d, y, se, size, shots) in trial_info.items():
        err = abs(labels[name] - y)
        require(err < F(2, 10**12), "Point mismatch")
        tab.append(
            (name, L, d, size, shots, float(labels[name]), float(y), se, float(err))
        )
    print(
        f"{len(tab)} logged point estimates. Maximum absolute discrepancy {max(r[-1] for r in tab):.9g}."
    )
    summary = []
    for d in (1, 2, 3):
        sub = [r for r in tab if r[0].startswith("sweep") and r[2] == d]
        x = [r[5] for r in sub]
        sd0, sd1 = pstdev(x), stdev(x)
        summary.append(
            (
                d,
                sub[0][4],
                x[0],
                sub[0][7],
                sd0,
                sd1,
                stdev(x[1:]),
                mean(r[7] for r in sub),
            )
        )
        print(
            f"d={d}: first-run SE {sub[0][7]:.8f}, plotted SD {sd0:.8f}, sample SD {sd1:.8f}"
        )
    print(
        f"Ratio of first-trial cubic to linear SE: {summary[-1][3] / summary[0][3]:.4f}"
    )
    first = runs["sweep-20"]
    L, d, b = parse(first)
    y, paired = compare(L, d, 2, b)
    print(
        f"Cubic minus quadratic on the same record: {float(y):.8f}, paired SE {paired:.8f}"
    )
    v = (7,) + (1,) * (L - 1)
    incomplete = b.copy()
    del incomplete[v]
    for k in range(3):
        require(summarize(L, k, incomplete) == summarize(L, k, b), "Unsupported change")
    require(
        summarize(L, 3, incomplete)["status"] == "missing", "Missing input was ignored"
    )
    single = b.copy()
    single[v] = (1, 1)
    require(
        summarize(L, 3, single)["status"] == "point only", "Insufficient data for SE"
    )
    edge = b.copy()
    edge[v] = (0, b[v][1])
    require(
        summarize(L, 3, edge)["status"] == "boundary", "Boundary count warning missing"
    )
    return {
        "first_cubic.csv": csvfile(FIELDS, [[r[k] for k in FIELDS] for r in first]),
        "reconstructed.csv": csvfile(
            (
                "run",
                "layers",
                "degree",
                "patterns",
                "shots",
                "printed",
                "calculated",
                "estimated_shot_se",
                "abs_difference",
            ),
            tab,
        ),
        "comparison.csv": csvfile(
            (
                "degree",
                "first_shots",
                "first_point",
                "first_se",
                "ten_sd_ddof0",
                "ten_sd_ddof1",
                "other_nine_sd_ddof1",
                "mean_of_ten_ses",
            ),
            summary,
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--notebook", type=Path, help="optional exact, unmodified .ipynb"
    )
    args = parser.parse_args()
    inputs = tuple((ROOT / k).read_bytes() for k in ["counts.csv", "references.csv"])
    if args.notebook:
        require(inputs == extract(args.notebook), "Archive tables differ")
        print("Input tables matched the pinned public notebook.")
    for name, contents in make(*inputs).items():
        # Compare floats rather than their final decimal digit across Python versions.
        actual = list(csv.reader(io.StringIO(contents.decode())))
        with (ROOT / name).open(newline="") as fp:
            archived = list(csv.reader(fp))
        require(len(actual) == len(archived) and actual[0] == archived[0], name)
        for a, b in zip(actual[1:], archived[1:]):
            require(len(a) == len(b), name)
            for i, j in zip(a, b):
                if i != j:
                    require(abs(float(i) - float(j)) < 1e-14, name)
    print("Saved estimates and failure tests passed.")


if __name__ == "__main__":
    main()
