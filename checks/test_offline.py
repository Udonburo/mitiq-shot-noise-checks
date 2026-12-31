"""Offline regression checks. Run with python -S test_offline.py."""

import csv
import io
import json
import subprocess
import sys
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import budget
import joint
import paired
import scars_error_bar
import scars_pair
import uf_zne
import which_gain
from one_run import ROOT

import demo


def execute(name, *args):
    return subprocess.run(
        [sys.executable, "-S", str(ROOT / name), *args],
        cwd=ROOT,
        check=True,
        stdout=subprocess.PIPE,
        encoding="utf-8",
    ).stdout


class Checks(unittest.TestCase):
    def test_csv_export_matches_reference_bytes(self):
        with TemporaryDirectory() as folder:
            output = Path(folder) / "results.csv"
            execute("verify.py", "--csv", str(output))
            self.assertEqual(output.read_bytes(), (ROOT / "by_trial.csv").read_bytes())

    def test_synthetic(self):
        a, b = joint.examples().values()
        self.assertEqual(a[0], b[0])
        self.assertAlmostEqual(a[1] / b[1], 2.0)
        self.assertAlmostEqual(a[1], 0.24670, places=5)

    def test_binary(self):
        (r, s), (l, _), (d, se) = demo.replay_zne()
        self.assertAlmostEqual(r, 0.629)
        self.assertAlmostEqual(s, 0.064194, places=6)
        self.assertAlmostEqual(d, r - l)
        self.assertGreater(se, 0)

    def test_uf_inputs(self):
        err, (n, m), a, b, k = uf_zne.check()
        self.assertLess(err, 2e-12)
        self.assertEqual((n, m, k), (1999996, 999998, 10))
        self.assertAlmostEqual(a, 0.00301748, places=8)
        self.assertAlmostEqual(b, 0.00105365, places=8)
        self.assertIn("failure tests passed", execute("check_archive.py"))
        self.assertIn(
            "Shared comparison has lower estimated SE in 10 of 10", execute("verify.py")
        )
        self.assertIn("All 165", execute("drop_one.py"))

    def test_tables_and_demo(self):
        with (ROOT / "paired.csv").open(newline="") as f:
            self.assertEqual(
                list(csv.reader(f)), list(csv.reader(io.StringIO(execute("paired.py"))))
            )
        html = (ROOT.parent / "Shot_Noise_Demo.html").read_text(encoding="utf-8")
        table = json.JSONDecoder().raw_decode(html.split("const rows=", 1)[1])[0]
        rows = paired.data()
        self.assertEqual(table, rows)
        shown = json.JSONDecoder().raw_decode(html.split("const gains=", 1)[1])[0]
        for name, runs in which_gain.gains().items():
            for values, run in zip(shown[name], runs, strict=True):
                for x, key in zip(values, ("two", "three", "gain", "gain_se")):
                    self.assertAlmostEqual(x, run[key], delta=1e-8)
        for branch in rows.values():
            self.assertTrue(all(x[4] > x[5] and x[6] < x[7] for x in branch))
        with (ROOT / "by_trial.csv").open(newline="") as f:
            old = list(csv.DictReader(f))
        for a, b in zip(rows["eight"], old, strict=True):
            for x, k in zip(
                a,
                [
                    "separate_shots",
                    "shared_shots",
                    "separate_difference",
                    "shared_difference",
                    "separate_se",
                    "shared_se",
                    "quadratic_se_original",
                    "quadratic_se_reused",
                ],
                strict=True,
            ):
                self.assertAlmostEqual(x, float(b[k]), places=12)

    def test_which_gain(self):
        gains = which_gain.gains()
        ratio = {k: [r["gain"] / r["gain_se"] for r in v] for k, v in gains.items()}
        self.assertGreater(min(ratio["zne"]), 50)
        self.assertLess(max(ratio["lre"]), 3)
        self.assertEqual(sum(x < 2 for x in ratio["lre"]), 9)
        self.assertEqual(
            [
                i + 1
                for i, r in enumerate(gains["lre"])
                if abs(1 - r["three"]) < abs(1 - r["two"])
            ],
            [1, 4, 9, 10],
        )
        self.assertTrue(all(r["gain"] > 0 for r in gains["lre"]))
        self.assertEqual(max(range(10), key=ratio["lre"].__getitem__), 5)
        self.assertEqual({r["shots"] for r in gains["lre"]}, {999_972})
        self.assertEqual({r["shots"] for r in gains["zne"]}, {999_998})
        for branch, key in (("one", "zne"), ("eight", "lre")):
            for row, run in zip(paired.data()[branch], gains[key], strict=True):
                self.assertAlmostEqual(row[3], run["gain"], places=12)
                self.assertAlmostEqual(row[5], run["gain_se"], places=12)

    def test_omitting_covariance_is_not_a_new_run(self):
        # Independent calculation via known Lagrange weights for scales 1,3,5,7.
        data = which_gain.gains()
        separate = paired.data()
        trials = list(uf_zne.cases())[20:]
        a = (15 / 8, -5 / 4, 3 / 8, 0)
        b = (35 / 16, -35 / 16, 21 / 16, -5 / 16)
        for i, (_, _, counts, _) in enumerate(trials):
            var_omit = var_pair = 0.0
            for scale, lo, hi in zip((1, 3, 5, 7), a, b, strict=True):
                h, n = counts[(scale,)]
                v = h * (n - h) / (n * n * (n - 1))
                var_omit += (lo**2 + hi**2) * v
                var_pair += (hi - lo) ** 2 * v
            shared, omitted, ratio, different = which_gain.se_comparison(
                data["zne"][i], separate["one"][i][4]
            )
            self.assertAlmostEqual(shared, var_pair**0.5, places=13)
            self.assertAlmostEqual(omitted, var_omit**0.5, places=13)
            self.assertAlmostEqual(ratio, (var_omit / var_pair)**0.5, places=12)
            self.assertTrue(2.96 < ratio < 2.98)
            self.assertNotAlmostEqual(omitted, different, places=5)
        self.assertAlmostEqual(separate["one"][0][4], 0.00301817313618, places=12)
        self.assertIn("2.9622 to 2.9714", execute("which_gain.py"))

    def test_scars_formula(self):
        actual, tutorial, fixed = scars_error_bar.repeats(0.44)
        self.assertAlmostEqual(fixed / actual, 1, delta=0.05)
        self.assertGreater(tutorial / actual, 1.4)
        self.assertAlmostEqual(scars_error_bar.corrected(0.026), 0.0171, places=4)

    def test_scars_paired_contrast(self):
        hist = scars_pair.load()
        values = scars_pair.stats(hist)
        self.assertEqual(sum(map(sum, hist)), 24576)
        line = scars_pair.fit(scars_pair.A, values)
        rich = scars_pair.fit(scars_pair.B, values)
        delta = scars_pair.fit(scars_pair.D, values)
        self.assertAlmostEqual(line[0], 0.3559773763020833, places=12)
        self.assertAlmostEqual(rich[0], 0.7822265625, places=12)
        self.assertAlmostEqual(delta[0], rich[0] - line[0], places=12)
        self.assertAlmostEqual(delta[1], 0.14689250650870836, places=12)
        self.assertNotAlmostEqual(delta[1] ** 2, line[1] ** 2 + rich[1] ** 2, places=5)
        with self.assertRaises(ValueError):
            scars_pair.stats(hist[:-1])
        hist[0][0] -= 1
        with self.assertRaises(ValueError):
            scars_pair.stats(hist)

    def test_sensitivity(self):
        m = budget.model()
        self.assertAlmostEqual(m["ratio_tuned"], 2.554368, places=6)
        self.assertAlmostEqual(m["ratio_fixed"], 3.532391, places=6)
        self.assertAlmostEqual(m["ratio_both"], 2.613545, places=6)


if __name__ == "__main__":
    unittest.main(verbosity=2)
