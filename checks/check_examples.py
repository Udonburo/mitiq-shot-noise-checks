"""Use error_bar.py on five of Mitiq's own example notebooks, with their code unchanged.

    git clone --depth 1 --branch v1.2.0 https://github.com/unitaryfoundation/mitiq
    python -m pip install "mitiq[qiskit]==1.2.0"
    python check_examples.py mitiq/docs/source/examples

For each notebook this runs its own cells up to the executor, makes one ordinary ZNE call,
and puts an error bar on the result. It then measures the same folded circuits again many
times with the notebook's executor and compares the error bar with the spread that occurs.
Run only on the reviewed Mitiq v1.2.0 checkout. This runs code from the supplied notebooks.
Use --smoke for a compatibility check. The full simulation takes several minutes.
"""

import argparse
import contextlib
import io
import re
import sys
import warnings
from pathlib import Path

import matplotlib
import numpy as np
from mitiq.zne import execute_with_zne
from mitiq.zne.inference import LinearFactory, RichardsonFactory
from mitiq.zne.scaling import fold_gates_at_random, fold_global

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from error_bar import error_bar, weights  # noqa: E402

FIVE = [1.0, 1.5, 2.0, 2.5, 3.0]
# notebook, cells to run first, circuit, executor, its shots, the notebook's own ZNE settings, repeats
EXAMPLES = [
    (
        "ibmq-backends",
        4,
        "circuit",
        "ibmq_executor",
        8192,
        LinearFactory(FIVE),
        fold_gates_at_random,
        200,
    ),
    (
        "cirq-ibmq-backends",
        3,
        "cirq_circuit",
        "cirq_ibm_executor",
        1024,
        LinearFactory(FIVE),
        fold_gates_at_random,
        600,
    ),
    (
        "layerwise-folding",
        11,
        "circuit",
        "executor",
        10_000,
        LinearFactory(FIVE),
        fold_gates_at_random,
        200,
    ),
    (
        "calibration-tutorial",
        4,
        "circuit",
        "execute_circuit",
        10_000,
        LinearFactory([1, 3, 5]),
        fold_gates_at_random,
        200,
    ),
    (
        "ggi_summer_school_solved",
        10,
        "compiled_circuit",
        "execute",
        100_000,
        RichardsonFactory([1.0, 2.0, 3.0]),
        fold_global,
        100,
    ),
]


def cells(path):
    """Code cells of a MyST notebook, without cell options and shell commands."""
    from sources import reviewed

    for body in re.findall(
        r"```\{code-cell\}[^\n]*\n(.*?)```", reviewed(path), re.DOTALL
    ):
        lines = body.split("\n")
        yield "\n".join(
            x
            for x in lines
            if not x.startswith(":") and not x.strip().startswith(("%", "!", "---"))
        )


def check(folder, name, first, circuit, executor, shots, factory, folding, repeats):
    space, folded = {"__name__": name}, []
    with contextlib.redirect_stdout(io.StringIO()):
        for i, code in enumerate(list(cells(folder / f"{name}.md"))[:first]):
            exec(compile(code, f"{name} cell {i}", "exec"), space)
        run = space[executor]
        value = execute_with_zne(
            space[circuit],
            lambda c: folded.append(c) or run(c),
            factory=factory,
            scale_noise=folding,
        )
        again = np.array([[run(c) for c in folded] for _ in range(repeats)])
    mine, error = error_bar(factory, shots, outcomes=(0, 1))
    np.testing.assert_allclose(mine, value, atol=1e-9, rtol=0.0, err_msg=name)
    if not repeats:
        print(
            f"| {name} | {shots:,} | {value:.4f} ± {error:.4f} | — | — | 0 |",
            flush=True,
        )
        return
    scales = factory.get_scale_factors()
    fit = weights(scales, 1 if isinstance(factory, LinearFactory) else len(scales) - 1)
    predicted = np.sqrt(np.mean((again * (1 - again) / (shots - 1)) @ fit**2))
    actual = np.std(again @ fit, ddof=1)
    print(
        f"| {name} | {shots:,} | {value:.4f} ± {error:.4f} | {predicted:.4f} | "
        f"{actual:.4f} | {repeats} |",
        flush=True,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "examples", type=Path, help="docs/source/examples in a Mitiq clone"
    )
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="Check compatibility with one call per example, without spread estimation",
    )
    args = parser.parse_args()
    folder = args.examples
    matplotlib.use("Agg")
    warnings.filterwarnings("ignore")
    print("| Example | Shots | ZNE value ± error bar | Predicted | Actual | Repeats |")
    print("|---|---:|---:|---:|---:|---:|")
    for example in EXAMPLES:
        check(folder, *example[:-1], 0 if args.smoke else example[-1])
