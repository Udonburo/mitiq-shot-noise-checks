"""Optional schema check against two unchanged public CSV files from research PR 29."""

import argparse
import csv
import hashlib
import io
import math
from pathlib import Path

from one_run import require

HASHES = (
    "6fa4c0829bd1f5e7ee565a0095ffcafa38badb29a8d0272c8679d62fcfadd9e6",
    "0ba8eb9729c61e99f3c57577fed538f4b06f17e14a6595ab5c031ac79e0a9163",
)
FIELDS = ["circuit", "backend", "result", "degree", "fold_multiplier", "num_chunks", "time"]


def count(path, digest):
    data = path.read_bytes()
    require(
        hashlib.sha256(data).hexdigest() == digest, "Use the original, unmodified CSV"
    )
    rows = csv.DictReader(io.StringIO(data.decode("utf-8")))
    require(rows.fieldnames == FIELDS, "Schema differs")
    return sum(
        int(row["degree"]) > 0
        and bool(row["result"])
        and math.isfinite(float(row["result"]))
        for row in rows
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("qft", type=Path)
    parser.add_argument("heisenberg", type=Path)
    a = parser.parse_args()
    nums = [count(p, d) for p, d in zip([a.qft, a.heisenberg], HASHES, strict=True)]
    require(nums == [424, 415], "Unexpected row counts")
    print("Positive degree, numeric result:", *nums, "Total:", sum(nums))
    print("Columns:", ", ".join(FIELDS))
    print("No per-pattern counts in these tables. Other records may exist.")
