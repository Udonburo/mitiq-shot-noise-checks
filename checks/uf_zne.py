"""Independent check of the one-chunk (univariate Richardson) branch of UF's sweep."""

import argparse
import csv
import io
import json
import math
import re
from collections import defaultdict
from fractions import Fraction as F
from hashlib import sha256
from pathlib import Path
from statistics import mean

from check_archive import SOURCE
from one_run import ROOT, compare, parse, require, summarize, weights


def extract(path):
    raw = path.read_bytes()
    require(sha256(raw).hexdigest() == SOURCE, "Use the pinned UF notebook")
    cells = json.loads(raw)["cells"]
    (cell,) = [c for c in cells if c.get("id") == "addressed-channels"]
    stream = "".join(
        "".join(o["text"]) for o in cell["outputs"] if o["output_type"] == "stream"
    )
    trials = stream.split("Trial number ")[1:]
    require(len(trials) == 30, "Unexpected degree sweep")
    buf = io.StringIO()
    writer = csv.writer(buf, lineterminator="\n")
    writer.writerow(("run", "degree", "scale", "shots", "all_zero", "printed"))
    for index, t in enumerate(trials):
        d = index // 10 + 1
        _, s, _ = t.split("Start running circuits.")
        (ref,) = re.findall(r"ZNE expectation value: (\S+)", s)
        entries = re.findall(
            r"Executing circuit with shots = (\d+)\s+Noise scaled value with scale factors \((\d+),\) is: (\S+)",
            s,
        )
        require(len(entries) == d + 1, "Unexpected degree")
        for ns, sc, ps in entries:
            n, p = int(ns), float(ps)
            h = round(n * p)
            require(
                n > 1 and h / n == p and 0 <= h <= n, "Cannot infer the event count"
            )
            writer.writerow([index, d, sc, n, h, ref])
    return buf.getvalue().encode()


def cases():
    trials = defaultdict(list)
    refs = {}
    with (ROOT / "uf_zne.csv").open(newline="") as f:
        for r in csv.DictReader(f):
            i = int(r["run"])
            trials[i].append(dict(r, layers=1, scales=r["scale"]))
            y = F(r["printed"])
            require(refs.setdefault(i, y) == y, "Inconsistent printed result")
    require(set(trials) == set(range(30)), "Expected 30 trials")
    for i in range(30):
        _, d, c = parse(trials[i])
        require(
            d == i // 10 + 1 and c.keys() == weights(1, d).keys(), "Unexpected scales"
        )
        # Standard Lagrange interpolation at zero, checked independently.
        t = [s[0] for s in c]
        w = {s: math.prod(F(-u, s - u) for u in t if s != u) for s in t}
        require(all(weights(1, d)[(s,)] == w[s] for s in t), "Weight check failed")
        yield (i, d, c, refs[i])


def check():
    rows = list(cases())
    est = [summarize(1, d, c) for i, d, c, y in rows]
    err = max(abs(est[i]["value"] - y) for i, d, c, y in rows)
    require(err < F(2, 10**12), "Univariate estimate mismatch")
    sep = []
    reuse = []
    shots = []
    for i in range(10):
        q, c = rows[i + 10][2], rows[i + 20][2]
        sep.append(math.sqrt(est[i + 10]["variance"] + est[i + 20]["variance"]))
        reuse.append(compare(1, 3, 2, c)[1])
        nq, nc = [sum(n for h, n in o.values()) for o in (q, c)]
        shots.append((nq + nc, nc))
    require(len(set(shots)) == 1, "Unexpected shot counts")
    return (
        float(err),
        shots[0],
        mean(sep),
        mean(reuse),
        sum(b < a for a, b in zip(sep, reuse)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--uf", type=Path, help="optional original UF notebook")
    args = parser.parse_args()
    if args.uf:
        require(
            extract(args.uf) == (ROOT / "uf_zne.csv").read_bytes(), "Source mismatch"
        )
        print("All univariate records match the original notebook.")
    err, (n1, n2), s1, s2, k = check()
    print(f"30 one-chunk Richardson estimates. Largest absolute discrepancy {err:.9g}.")
    print("Mean estimated SE of cubic minus quadratic, ten trials")
    print(f"Independent {n1:,} shots, {s1:.8f}. Shared {n2:,} shots, {s2:.8f}.")
    print(f"Lower SE for the shared difference in {k} of 10 trials.")
