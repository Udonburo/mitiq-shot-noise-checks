"""Compare two fits on the same simulated quantum scars observations.

python -S scars_pair.py
python scars_pair.py --mitiq
python scars_pair.py --simulate /path/to/mitiq/docs/source/examples

The first command needs only Python. The second checks the prototype against a
separate rational calculation. The third regenerates a local simulation using
selected, hash-checked cells of the Mitiq v1.2.0 tutorial, with explicit seeds.
No network access or quantum hardware is needed.
"""

from __future__ import annotations

import argparse
import csv
import math
import re
import sys
from fractions import Fraction as F
from pathlib import Path

PATH = Path(__file__).resolve().parent
SCALES = (1.0, 1.25, 1.5)
SCORES = tuple(range(-6, 7, 2))
COUNT = 8192
LABELS = ["scale"] + ["score6_" + str(x) for x in SCORES]
# Intercepts of an unweighted straight line and a quadratic interpolant.
A = (F(17, 6), F(1, 3), F(-13, 6))
B = (F(15), F(-24), F(10))
D = tuple(b - a for a, b in zip(A, B, strict=True))


def simulate(folder):
    import numpy as np
    from mitiq.zne.scaling import fold_gates_at_random
    from qiskit.quantum_info import Statevector
    from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
    from qiskit_aer import AerSimulator
    from sources import reviewed

    source = reviewed(folder / "quantum_simulation_scars_ibmq.md")
    cells = re.findall(r"```\{code-cell\}[^\n]*\n(.*?)```", source, re.DOTALL)
    env = {}
    # Imports, evolution, scoring, simulator settings and 11-step circuit.
    for i in (1, 2, 3, 4, 5, 7, 8):
        exec(compile(cells[i], f"scars cell {i}", "exec"), env)
    assert env["USE_REAL_HARDWARE"] is False and env["n_dt"] == 11
    pm = generate_preset_pass_manager(
        optimization_level=0,
        basis_gates=env["noise_model"].basis_gates,
        seed_transpiler=27,
    )
    rows, exact = [], []
    score = np.array(
        [env["staggered_mz"](6, {format(k, "06b"): 1})[0] for k in range(64)]
    )
    ideal = (
        Statevector.from_instruction(
            env["test_circuit"].remove_final_measurements(inplace=False)
        ).probabilities()
        @ score
    )
    print(f"Ideal simulated observable at step 11: {ideal:.8f}")
    ref = AerSimulator(method="density_matrix", noise_model=env["noise_model"])
    for i, scale in enumerate(SCALES):
        folded = fold_gates_at_random(env["test_circuit"], scale, seed=27 + i)
        ready = pm.run(folded)
        # Direct Aer jobs give each batch its own simulator seed.
        counts = (
            env["backend"]
            .run(ready, shots=COUNT, seed_simulator=6260 + i)
            .result()
            .get_counts()
        )
        values = np.asarray(env["staggered_mz"](6, counts))
        nums = np.rint(6 * values).astype(int)
        np.testing.assert_allclose(nums / 6, values, atol=1e-14)
        rows.append([int(np.count_nonzero(nums == k)) for k in SCORES])
        # Reference for this fixed circuit, without finite-shot sampling.
        ready.remove_final_measurements()
        ready.save_probabilities()
        prob = np.asarray(ref.run(ready).result().data()["probabilities"])
        prob = prob / prob.sum()
        mu = prob @ score
        exact.append((mu, prob @ (score - mu) ** 2 / COUNT))
    for name, w in [("Linear", A), ("Richardson", B), ("Difference", D)]:
        center, sd = fit(w, exact)
        print(f"Model at fixed folds, {name}: mean {center:+.8f}, sampling SD {sd:.8f}")
    return rows


def load():
    with (PATH / "scars_pair.csv").open(newline="") as f:
        reader = csv.reader(f)
        if next(reader) != LABELS:
            raise ValueError("Score labels changed")
        raw = list(reader)
    if tuple(float(x[0]) for x in raw) != SCALES:
        raise ValueError("Missing, reordered or unexpected scales")
    return [list(map(int, x[1:])) for x in raw]


def stats(rows):
    """The seven scores are k/6, with k = -6, -4, ..., 6."""
    out = []
    if len(rows) != 3:
        raise ValueError("Expected three measurement batches")
    for row in rows:
        n = sum(row)
        if n != COUNT or min(row) < 0 or len(row) != len(SCORES):
            raise ValueError("Invalid score counts")
        mean = F(sum(k * c for k, c in zip(SCORES, row)), 6 * n)
        second = F(sum(k * k * c for k, c in zip(SCORES, row)), 36 * n)
        out.append((mean, (second - mean**2) / (n - 1)))
    return out


def fit(w, values):
    estimate = sum(c * m for c, (m, v) in zip(w, values, strict=True))
    var = sum(c * c * v for c, (m, v) in zip(w, values, strict=True))
    return float(estimate), math.sqrt(var)


def verify(values):
    import numpy as np
    from mitiq.zne.inference import LinearFactory, RichardsonFactory

    sys.path.insert(0, str(PATH.parent))
    from error_bar import change, error_bar

    errs = [math.sqrt(v) for m, v in values]
    for cls, w in [(LinearFactory, A), (RichardsonFactory, B)]:
        factory = cls(list(SCALES))
        for s, (m, v) in zip(SCALES, values, strict=True):
            factory.push({"scale_factor": s}, float(m))
        np.testing.assert_allclose(
            error_bar(factory, errors=errs), fit(w, values), atol=1e-10, rtol=0
        )
        np.testing.assert_allclose(
            change(factory, errors=errs), fit(D, values), atol=1e-10, rtol=0
        )
    print("Both Mitiq fits and the shared-data contrast agree with the rational check.")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--simulate", type=Path, metavar="EXAMPLES_DIR")
    parser.add_argument("--mitiq", action="store_true")
    args = parser.parse_args()
    rows = simulate(args.simulate) if args.simulate else load()
    vals = stats(rows)
    print(
        "Independent local simulation, six qubits, step 11. Three batches of 8192 shots."
    )
    for name, w in [("Linear", A), ("Richardson", B), ("Richardson minus linear", D)]:
        est, se = fit(w, vals)
        print(f"{name:24s} {est:+.6f} +/- {se:.6f} (1 estimated shot-noise SE)")
    if args.simulate:
        print("Score histograms match bundled record:", rows == load())
    if args.mitiq or args.simulate:
        verify(vals)


if __name__ == "__main__":
    main()
