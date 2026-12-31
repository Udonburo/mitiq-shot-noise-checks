"""Rerun Mitiq's quantum scars tutorial and test the error bar it prints.

    git clone --depth 1 --branch v1.2.0 https://github.com/unitaryfoundation/mitiq
    python -m pip install "mitiq[qiskit]==1.2.0"
    python check_scars.py mitiq/docs/source/examples

This executes notebook code. Use only a reviewed local Mitiq v1.2.0 checkout.
Takes the tutorial's own functions, noise model, shots and scale factors. The exact outcome
probabilities of each folded circuit give the true shot-noise spread of the linear ZNE value.
Compares it with the tutorial's error bar, and with the same formula minus one square root.
"""

import argparse
import re
import warnings
from pathlib import Path

import numpy as np
import qiskit
from mitiq.interface.mitiq_qiskit.qiskit_utils import initialized_depolarizing_noise
from mitiq.zne.scaling import fold_gates_at_random
from qiskit.transpiler.preset_passmanagers import generate_preset_pass_manager
from qiskit_aer import AerSimulator

L, V, OMEGA, DT = 6, 1, 0.24, 1
SCALES, SHOTS = np.array([1.0, 1.25, 1.5]), 8192
X = np.repeat(SCALES, SHOTS)
LEVERAGE = np.sqrt(1 / X.size + X.mean() ** 2 / np.sum((X - X.mean()) ** 2))
FIT = np.linalg.pinv(np.vander(SCALES, 2, increasing=True))[0]


def tutorial_functions(folder):
    from sources import reviewed

    text = reviewed(folder / "quantum_simulation_scars_ibmq.md")
    space = {"np": np, "qiskit": qiskit}
    for name in ("trotter_evolution_H", "LinearFit"):
        (cell,) = [
            c
            for c in re.findall(r"```\{code-cell\} ipython3\n(.*?)```", text, re.DOTALL)
            if f"def {name}(" in c
        ]
        exec(compile(cell, name, "exec"), space)
    return space["trotter_evolution_H"], space["LinearFit"]


def main(folder):
    step, linear_fit = tutorial_functions(folder)
    noise = initialized_depolarizing_noise(noise_level=0.02)
    simulator = AerSimulator(method="density_matrix", noise_model=noise)
    passes = generate_preset_pass_manager(
        backend=simulator, optimization_level=0, basis_gates=noise.basis_gates
    )
    # Staggered magnetization of each bit string. The last character is qubit 0.
    signs = (-1.0) ** (1 + np.arange(L)[::-1])
    bits = np.array([[int(b) for b in format(i, f"0{L}b")] for i in range(2**L)])
    score = (1 - 2 * bits) @ signs / L
    rng, ratios = np.random.default_rng(2), []
    np.random.seed(0)
    print("steps  true spread  tutorial  one square root")
    for steps in range(41):
        circuit = qiskit.QuantumCircuit(L)
        circuit.x(range(1, L, 2))
        for _ in range(steps):
            circuit = circuit.compose(step(L, V, OMEGA, DT))
        circuit.measure_all()
        samples, variance = [], []
        for scale in SCALES:
            folded = fold_gates_at_random(circuit, scale)
            ready = passes.run(folded.remove_final_measurements(inplace=False))
            ready.save_probabilities()
            p = np.asarray(simulator.run(ready).result().data()["probabilities"])
            p = p / p.sum()
            variance.append(p @ score**2 - (p @ score) ** 2)
            samples.append(np.repeat(score, rng.multinomial(SHOTS, p)))
        true = np.sqrt(np.array(variance) / SHOTS @ FIT**2)
        printed = linear_fit(X, np.concatenate(samples))[2]
        fixed = printed**2 / LEVERAGE  # sqrt(RSE) * k becomes RSE * k
        ratios.append((printed / true, fixed / true))
        if steps in (0, 1, 11, 20, 40):
            print(f"{steps:5d} {true:12.4f} {printed:9.4f} {fixed:16.4f}")
    tutorial, corrected = np.array(ratios).T
    print(
        f"Tutorial / true over 41 points: median {np.median(tutorial):.2f}, "
        f"range {tutorial.min():.2f} to {tutorial.max():.2f}"
    )
    print(f"One square root / true: {corrected.min():.2f} to {corrected.max():.2f}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument(
        "examples", type=Path, help="docs/source/examples in a Mitiq clone"
    )
    warnings.filterwarnings("ignore")
    main(parser.parse_args().examples)
