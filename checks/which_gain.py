"""How large is the change relative to shot noise? Runs from UF's LRE notebook, one at a time.

Raising the extrapolation degree from 2 to 3 raises both methods' answers. The notebook
repeats every run ten times to get error bars. This script gets them from one run: both
degrees use the same degree-3 counts, so no circuit is run again. Standard library only.
"""

from math import hypot, sqrt

from one_run import compare, summarize
from paired import data as design_data
from paired import lre_cases
from uf_zne import cases


def gains():
    """Ten trials per method. Degree 2, degree 3, the change and its error bar."""
    zne = [counts for _, _, counts, _ in cases()][20:]
    out = {}
    for name, layers, runs in (("zne", 1, zne), ("lre", 8, lre_cases()[20:])):
        out[name] = rows = []
        for counts in runs:
            two, three = (summarize(layers, d, counts) for d in (2, 3))
            gain, error = compare(layers, 3, 2, counts)
            rows.append(
                {
                    "two": float(two["value"]),
                    "two_se": sqrt(two["variance"]),
                    "three": float(three["value"]),
                    "three_se": sqrt(three["variance"]),
                    "gain": float(gain),
                    "gain_se": error,
                    "shots": sum(n for _, n in counts.values()),
                }
            )
    return out


def se_comparison(row, separate_se):
    """For one trial, distinguish an omitted covariance from a separate run."""
    paired = row["gain_se"]
    omitted = hypot(row["two_se"], row["three_se"])
    if paired <= 0:
        raise ValueError("An SE ratio needs a positive denominator")
    return paired, omitted, omitted / paired, separate_se


def print_comparison(records):
    """Print the three different SE calculations on the same line."""
    separate = design_data()
    print("\nEstimated shot-noise SE of degree 3 minus degree 2")
    print("Method    Trial     Shared    Cov omitted    Ratio   Separate runs")
    for name, branch in (("zne", "one"), ("lre", "eight")):
        ratios = []
        for i, (row, design) in enumerate(
            zip(records[name], separate[branch], strict=True), 1
        ):
            shared, omitted, ratio, actual = se_comparison(row, design[4])
            ratios.append(ratio)
            print(
                f"{name.upper():8s} {i:6d}  {shared:9.6f}  {omitted:13.6f}"
                f"  {ratio:7.4f}   {actual:13.6f}"
            )
        print(f"{name.upper()} range of ratios: {min(ratios):.4f} to {max(ratios):.4f}")
    print("Ratio = SE ignoring covariance / paired SE, both from one cubic record.")
    print("Separate runs uses the notebook's own independent degree-2 and degree-3 data.")


def pooled(rows):
    """Mean change over independent runs, with its standard error."""
    n = len(rows)
    return sum(r["gain"] for r in rows) / n, sqrt(
        sum(r["gain_se"] ** 2 for r in rows)
    ) / n


if __name__ == "__main__":
    data = gains()
    for trial in range(10):
        print(f"Trial {trial + 1}")
        for name, label in (("zne", "1-chunk ZNE"), ("lre", "LRE")):
            r = data[name][trial]
            print(
                f"  {label:13s} {r['two']:.3f} -> {r['three']:.3f}"
                f"   change {r['gain']:+.4f} +- {r['gain_se']:.4f}"
                f"   {abs(r['gain']) / r['gain_se']:5.1f} times its error bar"
            )
    for name, label in (("zne", "1-chunk ZNE"), ("lre", "LRE")):
        ratio = [abs(r["gain"]) / r["gain_se"] for r in data[name]]
        gain, error = pooled(data[name])
        print(
            f"{label}: {min(ratio):.1f} to {max(ratio):.1f} times in single runs. "
            f"Mean of all ten {gain:+.4f} +- {error:.4f}, {gain / error:.1f} times"
        )
        closer = [
            i + 1
            for i, r in enumerate(data[name])
            if abs(r["three"] - 1) < abs(r["two"] - 1)
        ]
        print(
            f"{label}: {sum(x < 2 for x in ratio)} changes below two SEs. Closer to 1 in {len(closer)} trials {closer}."
        )
    print_comparison(data)
    print("Shot noise only. Excludes extrapolation bias and drift.")
