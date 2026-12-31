# /// script
# requires-python = ">=3.11,<3.13"
# dependencies = ["mitiq==1.2.0", "cirq-core==1.6.1", "numpy==2.2.6"]
# ///
"""Compare fit uncertainty and shot noise on identical ZNE inputs.

Run from the repository root with uv run --python 3.12 checks/compare_zne.py
or use Python 3.11/3.12 with requirements.txt installed. No backend is used.
Generated with Codex. SPDX-License-Identifier: GPL-3.0-only
"""

import sys
from math import hypot, sqrt
from pathlib import Path

import mitiq
import numpy as np
import scars_pair
import uf_zne
from mitiq.zne.inference import LinearFactory, RichardsonFactory
from one_run import compare, require

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from error_bar import change, error_bar, weights

SCALES = [1, 2, 3]
CURVED = [0.75, 0.60, 0.50]
DRAWS = 100_000


def close(actual, expected):
    np.testing.assert_allclose(actual, expected, atol=1e-11, rtol=1e-9)


def replay(cls, scales, means, shots, errors=None):
    """Pass shot_list through the real factory and retain its fit diagnostics."""
    record = dict(zip(scales, means, strict=True))
    seen = []

    def observe(scale, shots):
        seen.append((scale, shots))
        return record[scale]

    factory = cls(scales, shot_list=shots).run_classical(observe)
    value = factory.reduce()
    require(seen == list(zip(scales, shots, strict=True)), "Wrong shot schedule")
    info = cls.extrapolate(scales, list(means), full_output=True)
    close(value, info[0])
    if cls is RichardsonFactory:
        require(info[1] is None and info[3] is None, "Unexpected fit covariance")
        try:
            factory.get_zero_noise_limit_error()
        except ValueError:
            fit_se = None
        else:
            raise AssertionError("Expected unavailable Richardson fit SE")
    else:
        fit_se = factory.get_zero_noise_limit_error()
        close(fit_se, info[1])
        close(fit_se**2, factory.get_parameters_covariance()[-1, -1])

    args = (
        {"shots": shots, "outcomes": (0, 1)} if errors is None else {"errors": errors}
    )
    point, shot_se = error_bar(factory, **args)
    close(point, value)
    return value, fit_se, shot_se, factory


def fixed_means():
    """Construct separate binary records with identical relative frequencies."""
    print("A. Fixed observed means (0.75, 0.60, 0.50) at scales 1, 2, 3")
    print(
        "Shots/scale   Linear fit SE   Linear shot SE   Richardson fit SE   Richardson shot SE"
    )
    for n in (100, 10_000):
        line, fit, ls, _ = replay(LinearFactory, SCALES, CURVED, [n] * 3)
        rich, rf, rs, _ = replay(RichardsonFactory, SCALES, CURVED, [n] * 3)
        close((line, rich, fit), (13 / 15, 0.95, sqrt(7 / 18) * 0.05))
        v = np.array(CURVED) * (1 - np.array(CURVED)) / (n - 1)
        close(ls**2, v @ [16 / 9, 1 / 9, 4 / 9])
        close(rs**2, v @ [9, 9, 1])
        print(f"{n:11}   {fit:13.8f}   {ls:14.8f}   {rf!s:>17}   {rs:18.8f}")
    _, fit, shot, _ = replay(LinearFactory, SCALES, [0.8, 0.7, 0.6], [100] * 3)
    close(fit, 0)
    require(shot > 0, "An exact line can still have shot noise")
    print(f"Collinear means, 100 shots/scale. Fit SE {fit:.2e}, shot SE {shot:.8f}.")


def repeat():
    """Check RMS reported SE against empirical and analytic sampling SD."""
    print(f"\nB. {DRAWS:,} independent binomial repetitions per case")
    print(
        "True p at 1,2,3       n     RMS fit SE   RMS shot SE   sample SD    exact SD   [linear]"
    )
    a = np.array([4.0, 1.0, -2.0]) / 3
    b = np.array([3.0, -3.0, 1.0])
    w = np.stack((a, b, b - a))
    second = np.array([1.0, -2.0, 1.0])
    for case, truth in enumerate((CURVED, [0.6, 0.6, 0.6])):
        p = np.array(truth)
        for n in (100, 10_000):
            rng = np.random.default_rng(20261231 + case + n)
            y = rng.binomial(n, p, size=(DRAWS, 3)) / n
            # RSS = (y1 - 2*y2 + y3)^2 / 6. Intercept leverage = 7/3.
            fit = abs(y @ second) * sqrt(7 / 18)
            estimates = y @ w.T
            variances = (y * (1 - y) / (n - 1)) @ (w**2).T
            # Check the batched formulas directly on the first eight draws.
            for i in range(8):
                line, lf, ls, _ = replay(LinearFactory, SCALES, y[i], [n] * 3)
                rich, _, rs, f = replay(RichardsonFactory, SCALES, y[i], [n] * 3)
                delta, ds = change(f, shots=n, outcomes=(0, 1))
                close([line, rich, delta], estimates[i])
                close(lf, fit[i])
                close([ls, rs, ds], np.sqrt(variances[i]))

            observed = estimates.std(axis=0, ddof=1)
            predicted = np.sqrt(variances.mean(axis=0))
            noise = p * (1 - p) / n
            exact = np.sqrt(w**2 @ noise)
            rms_fit = sqrt(np.mean(fit**2))
            target = sqrt(7 / 18 * ((p @ second) ** 2 + noise @ second**2))
            np.testing.assert_allclose(rms_fit, target, rtol=0.015)
            np.testing.assert_allclose(observed, exact, rtol=0.015)
            np.testing.assert_allclose(predicted, exact, rtol=0.015)
            if case == 1:
                close(target, exact[0])  # Flat response, equal variance.
            print(
                f"{truth!s:20} {n:5}    {rms_fit:.8f}    {predicted[0]:.8f}"
                f"  {observed[0]:.8f}  {exact[0]:.8f}"
            )


def scars():
    """Compare fits of three batch means, not regression on individual shots."""
    print("\nC. Six-qubit simulation, 8,192 shots per scale, seven scores")
    values = scars_pair.stats(scars_pair.load())
    x = list(scars_pair.SCALES)
    y = [float(m) for m, _ in values]
    se = [sqrt(v) for _, v in values]
    n = [scars_pair.COUNT] * 3
    line, fit, ls, _ = replay(LinearFactory, x, y, n, se)
    rich, rf, rs, f = replay(RichardsonFactory, x, y, n, se)
    delta, ds = change(f, errors=se)
    close((line, ls), scars_pair.fit(scars_pair.A, values))
    close((rich, rs), scars_pair.fit(scars_pair.B, values))
    close((delta, ds), scars_pair.fit(scars_pair.D, values))
    close(fit, sqrt(77) * abs(y[0] - 2 * y[1] + y[2]) / 6)
    print(f"Linear       {line:+.7f}  fit SE {fit:.7f}  shot SE {ls:.7f}")
    print(f"Richardson   {rich:+.7f}  fit SE {rf!s:9}  shot SE {rs:.7f}")
    print(f"Difference   {delta:+.7f}                    shot SE {ds:.7f}")


def same_means():
    """Change the spread of seven-valued scores at fixed means and sample sizes."""
    rows = np.array(scars_pair.load())
    scores = np.arange(-3, 4)  # Three times the measured score.
    totals = rows @ scores
    n = rows.sum(axis=1)
    # For this record each mean lies between scores 0 and 1 in these units.
    require(np.all((totals >= 0) & (totals <= n)), "Unexpected score means")
    narrow = np.zeros_like(rows)
    narrow[:, 3], narrow[:, 4] = n - totals, totals
    # Start at -3. Use as many +3 scores as possible, plus an interior score
    # where needed to preserve the sum exactly.
    wide = np.zeros_like(rows)
    for i, (count, total) in enumerate(zip(n, totals)):
        full, rest = divmod(total + 3 * count, 6)
        wide[i, 6] = full
        wide[i, 0] = count - full
        if rest:
            wide[i, 0] -= 1
            wide[i, rest] += 1

    print("Same means and shots. Only the middle row comes from the simulation.")
    print("Record             Linear fit SE   Linear shot SE   Difference   Paired SE")
    for name, counts in (
        ("Constructed A", narrow),
        ("Saved sample", rows),
        ("Constructed B", wide),
    ):
        np.testing.assert_array_equal(counts.sum(axis=1), n)
        np.testing.assert_array_equal(counts @ scores, totals)
        values = scars_pair.stats(counts.tolist())
        y = [float(m) for m, _ in values]
        se = [sqrt(v) for _, v in values]
        _, fit, ls, f = replay(
            LinearFactory, list(scars_pair.SCALES), y, n.tolist(), se
        )
        delta, ds = change(f, errors=se)
        close((delta, ds), scars_pair.fit(scars_pair.D, values))
        close((fit, delta), (0.0512372798499, 0.426249186198))
        print(f"{name:16}   {fit:13.7f}   {ls:14.7f}   {delta:+10.7f}   {ds:9.7f}")


def nested():
    """Fit the quadratic on the first three scales and the cubic on all four."""
    print("\nD. UF simulation, two Richardson degrees from each cubic record")
    ratios = []
    for _, degree, block, printed in uf_zne.cases():
        if degree != 3:
            continue
        x = [1, 3, 5, 7]
        hits, shots = zip(*(block[(k,)] for k in x))
        n = list(shots)
        y = np.array(hits) / n
        lo, _, sl, _ = replay(RichardsonFactory, x[:3], y[:3], n[:3])
        hi, _, sh, _ = replay(RichardsonFactory, x, y, n)
        close(hi, float(printed))
        # The quadratic uses none of the scale-7 shots.
        a = np.r_[weights(x[:3], 2), 0.0]
        b = weights(x, 3)
        v = y * (1 - y) / (np.array(n) - 1)
        cov = (a * b) @ v
        paired = sqrt((b - a) ** 2 @ v)
        ignored = hypot(sl, sh)
        close(paired**2, sl**2 + sh**2 - 2 * cov)
        delta, se = compare(1, 3, 2, block)
        close((hi - lo, paired), (float(delta), se))
        ratios.append(ignored / paired)
        if len(ratios) == 1:
            print(f"Trial 1: {lo:.6f} -> {hi:.6f}. Fit SE unavailable for both.")
            print(
                f"Change {hi - lo:+.7f}  shared SE {paired:.7f}"
                f"  ignoring overlap {ignored:.7f}"
            )
    require(len(ratios) == 10, "Missing cubic records")
    print(f"Ratio across ten trials: {min(ratios):.4f} .. {max(ratios):.4f}")


if __name__ == "__main__":
    print(f"Mitiq {mitiq.__version__}, NumPy {np.__version__}")
    require(mitiq.__version__ == "1.2.0", "Use the pinned Mitiq version")
    fixed_means()
    repeat()
    scars()
    same_means()
    nested()
    print("PASS. Conditional on fixed circuits. Excludes bias and drift.")
