"""Shot noise conditional on the realized folds. No hardware or cloud calls.

The default-path run uses Mitiq's random folding with no override.
The separate four-circuit suite fixes the random fold seed for reproduction.
"""

import csv
from functools import partial
from pathlib import Path

import cirq
import mitiq
import numpy as np
from mitiq.zne import execute_with_zne
from mitiq.zne.inference import LinearFactory, RichardsonFactory
from mitiq.zne.scaling import fold_gates_at_random
from one_run import require

from demo import replay_zne

ROOT = Path(__file__).resolve().parent
SCALES = [1.0, 2.0, 3.0]
R = np.array([3.0, -3.0, 1.0])
L = np.array([4.0, 1.0, -2.0]) / 3.0
W = np.stack((R, L, R - L))
DRAWS = 50_000


def circuits():
    a, b, c = cirq.LineQubit.range(3)

    def mirror(body):
        return body + cirq.inverse(body)

    return {
        "ramsey": cirq.Circuit(
            cirq.H(a),
            cirq.rz(0.4)(a),
            cirq.rz(0.4)(a),
            cirq.rz(0.4)(a),
            cirq.H(a),
            cirq.Z(a),
        ),
        "bell": cirq.Circuit(
            cirq.H(a),
            cirq.CNOT(a, b),
            cirq.Z(a),
            cirq.CNOT(b, a),
            cirq.ry(0.27)(a),
            cirq.CZ(a, b),
        ),
        "ghz-echo": mirror(cirq.Circuit(cirq.H(a), cirq.CNOT(a, b), cirq.CNOT(b, c))),
        "rotation-echo": mirror(
            cirq.Circuit(
                cirq.ry(0.73)(a),
                cirq.CNOT(a, b),
                cirq.rx(0.25)(b),
                cirq.CZ(a, b),
                cirq.H(b),
            )
        ),
    }


def probability(c):
    sim = cirq.DensityMatrixSimulator(dtype=np.complex128)
    rho = sim.simulate(c.with_noise(cirq.depolarize(0.004))).final_density_matrix
    return float(rho[0, 0].real)


def run(circuit, shots, rng, seeded=True):
    """Record the three binary outcomes as they return, one batch per scale."""
    probs, hits = [], []

    def collect(folded: cirq.Circuit) -> float:
        n = int(shots[len(hits)])
        p = probability(folded)
        h = int(rng.binomial(n, p))
        probs.append(p)
        hits.append(h)
        return h / n

    if seeded:
        z = execute_with_zne(
            circuit, collect, scale_noise=partial(fold_gates_at_random, seed=27)
        )
    else:
        z = execute_with_zne(circuit, collect)
    require(len(hits) == 3, "Unexpected number of batches")
    y = np.array(hits) / shots
    fit = [z, LinearFactory.extrapolate(SCALES, y.tolist())]
    np.testing.assert_allclose(W[:2] @ y, fit, atol=1e-12, rtol=0.0)
    np.testing.assert_allclose(
        R @ y, RichardsonFactory.extrapolate(SCALES, y.tolist()), atol=1e-12, rtol=0.0
    )
    return np.array(probs), np.array(hits)


def check_spread(p, n, rng):
    # Replicate the measurement stage only, holding noise and folds fixed.
    y = rng.binomial(n, p, size=(DRAWS, 3)) / n
    est = y @ W.T
    v = y * (1 - y) / (n - 1)
    var = v @ (W**2).T
    np.testing.assert_allclose(
        var[:, 2], var[:, 0] + var[:, 1] - 2 * v @ (R * L), atol=1e-15, rtol=1e-12
    )
    pred = np.sqrt(var.mean(axis=0))
    actual = est.std(axis=0, ddof=1)
    exact = np.sqrt(W**2 @ (p * (1 - p) / n))
    require(np.all(exact > 0), "Degenerate test case")
    gap = np.abs(pred / actual - 1)
    require(
        np.all(gap < 0.05) and np.all(np.abs(actual / exact - 1) < 0.05),
        "Check noise model and sampling",
    )
    return pred, actual, exact, gap


def check_joint():
    """Verify the illustrative records through the Mitiq measurement path."""
    from joint import HIST, examples
    from mitiq import MeasurementResult, Observable, PauliString

    observ = Observable(PauliString("ZI"), PauliString("IZ"))
    require(observ.ngroups == 1, "Expected one jointly measured group")
    for label, counts in HIST.items():
        captured = []

        def replay(
            _: cirq.Circuit, counts=counts, captured=captured
        ) -> MeasurementResult:
            # Synthetic data supplied by us. This callback simulates no physics.
            m = MeasurementResult.from_counts(counts)
            captured.append(m.to_dict())
            return m

        result = execute_with_zne(circuits()["bell"], replay, observable=observ)
        require(
            len(captured) == 3 and all(c["counts"] == counts for c in captured),
            "Lost a histogram in the Mitiq path",
        )
        z, se = examples()[label]
        np.testing.assert_allclose(result, z, atol=1e-12, rtol=0.0)
        # Cross-check the compressed calculation using expanded shot scores.
        sample = np.array(
            [2 - 2 * bits.count("1") for bits, h in counts.items() for _ in range(h)]
        )
        check = np.sqrt((R @ R) * sample.var(ddof=1) / len(sample))
        np.testing.assert_allclose(check, se, atol=1e-12, rtol=0.0)
        print(f"Synthetic {label}: Mitiq {result.real:.3f}, shot-noise SE {se:.6f}.")


def check_uf():
    """Check the notebook's coefficients on a grid, without rerunning physics."""
    from collections import defaultdict

    from mitiq.lre import combine_results
    from mitiq.lre.multivariate_scaling.layerwise_folding import (
        get_scale_factor_vectors,
    )
    from one_run import parse, summarize
    from uf_zne import cases

    gaps = []
    for i, d, c, y in cases():
        scales = [s[0] for s in c]
        points = [h / n for h, n in c.values()]
        v = RichardsonFactory.extrapolate(scales, points)
        gaps.append(abs(v - float(y)))
    require(len(gaps) == 30 and max(gaps) < 1e-9, "Richardson replay failed")
    print(f"UF one-chunk grid vs RichardsonFactory. Max difference {max(gaps):.2g}.")
    groups = defaultdict(list)
    with (ROOT / "counts.csv").open(newline="") as f:
        for row in csv.DictReader(f):
            if row["run"].startswith("sweep-"):
                groups[row["run"]].append(row)
    # Only the number of layers enters the weights. This is no device model.
    grid = cirq.Circuit(cirq.Moment(cirq.X(cirq.LineQubit(0))) for _ in range(8))
    gaps = []
    for rows in groups.values():
        L, d, c = parse(rows)
        order = get_scale_factor_vectors(grid, d, 1)
        require(L == 8 and set(order) == c.keys(), "Incompatible LRE design")
        measured = [c[s][0] / c[s][1] for s in order]
        value = combine_results(measured, grid, d, 1)
        gaps.append(abs(value - float(summarize(L, d, c)["value"])))
    require(len(gaps) == 30 and max(gaps) < 1e-9, "LRE replay failed")
    print(
        f"UF eight-layer grid vs lre.combine_results. Max difference {max(gaps):.2g}."
    )


def main():
    require(mitiq.__version__ == "1.2.0", "Use the versions in requirements.txt")
    check_uf()
    check_joint()
    cases = circuits()
    n0 = np.array([1000] * 3)
    run(cases["ramsey"], n0, np.random.default_rng(7), seeded=False)
    print("Unmodified execute_with_zne call agrees with reconstruction.")
    print("Separate seeded suite. 50,000 draws per design, conditional on fixed folds.")
    print("Relative errors |RMS(SE)/sample SD - 1|")
    print("circuit          shots               Richardson    linear    difference")
    gaps = []
    for i, (name, circuit) in enumerate(cases.items()):
        for j, n in enumerate([n0, np.array([1600, 900, 500])]):
            p, h = run(circuit, n, np.random.default_rng(501 + 2 * i + j))
            _pred, _actual, _exact, err = check_spread(
                p, n, np.random.default_rng(1001 + 2 * i + j)
            )
            gaps.extend(err)
            print(
                f"{name:16} {n.tolist()!s:20} {err[0]:9.3%} {err[1]:10.3%} {err[2]:12.3%}"
            )
            if (i, j) == (0, 0):
                with (ROOT / "zne.csv").open(newline="") as f:
                    rows = list(csv.DictReader(f))
                require(
                    [int(r["scale"]) for r in rows] == [1, 2, 3], "Bad saved scales"
                )
                np.testing.assert_array_equal(h, [int(r["hits"]) for r in rows])
                np.testing.assert_array_equal(n, [int(r["shots"]) for r in rows])
                means, errors = zip(*replay_zne())
                np.testing.assert_allclose(W @ (h / n), means)
                np.testing.assert_allclose(
                    np.sqrt(W**2 @ ((h / n) * (1 - h / n) / (n - 1))), errors
                )
    v = replay_zne()
    print(f"Offline Ramsey example. Richardson {v[0][0]:.6f} +/- {v[0][1]:.6f}.")
    print(f"{len(gaps)} checks. Largest relative discrepancy {max(gaps):.3%}.")
    print(
        "Numerical check of a conditional model. No test of extrapolation bias or real devices."
    )


if __name__ == "__main__":
    main()
