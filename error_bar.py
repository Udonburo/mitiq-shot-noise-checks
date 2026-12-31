"""Put a shot-noise error bar on a Mitiq ZNE result, after the run.

    from mitiq.zne import execute_with_zne
    from mitiq.zne.inference import RichardsonFactory
    from error_bar import change, error_bar

    factory = RichardsonFactory([1, 2, 3])
    execute_with_zne(circuit, executor, factory=factory)   # retain this factory

    value, error = error_bar(factory, shots=1000, outcomes=(0, 1))
    gain, gain_error = change(factory, shots=1000, outcomes=(0, 1))

Mitiq keeps the measured values in the factory. The zero-noise value is a weighted
sum of them, and so is the difference between two fits. That gives the error bars
with no extra circuits.

This first version handles Richardson and linear fits with num_to_average=1, which is
Mitiq's default. Each measured value must be one of these:
  - the average of a two-outcome measurement. Use outcomes=(0, 1) for the probability
    of a bitstring and outcomes=(-1, 1) for one Pauli expectation value.
  - any average whose standard error you already know. Pass errors=[...] instead of shots.

Use the unrounded sample means and actual retained shots, one independent batch
per scale. A factory cannot tell us how the executor computed its scalar outputs.
This example assumes fixed circuits and independent shots. Supplied SEs must be
SEs of the individual means. This code excludes drift and extrapolation bias.
Run `python error_bar.py` for a worked example. GPL-3.0-only. Written with AI assistance.
"""

import warnings
from numbers import Integral

import numpy as np
from mitiq.zne.inference import LinearFactory, RichardsonFactory


def _real(a, name):
    a = np.asarray(a)
    if (
        a.dtype.kind not in "iufc"
        or np.any(np.imag(a) != 0)
        or not np.isfinite(a).all()
    ):
        raise ValueError(f"{name} must be finite and real")
    return a.real.astype(float)


def weights(scale_factors, degree):
    """Weights for an unweighted polynomial fit evaluated at zero."""
    x = _real(scale_factors, "scale factors")
    if x.ndim != 1 or len(x) < 2 or np.any(x <= 0) or len(set(x)) != len(x):
        raise ValueError("Use at least two distinct positive scales")
    if (
        isinstance(degree, bool)
        or not isinstance(degree, Integral)
        or not 1 <= degree < len(x)
    ):
        raise ValueError("Degree must be between 1 and the number of scales minus one")
    # Center and scale the basis so powers do not grow with the noise scale.
    midpoint = (x.max() + x.min()) / 2
    radius = (x.max() - x.min()) / 2
    design = np.vander((x - midpoint) / radius, degree + 1, increasing=True)
    target = (-midpoint / radius) ** np.arange(degree + 1)
    if not np.isfinite(target).all():
        raise ValueError("Unstable extrapolation grid")
    w, _, rank, _ = np.linalg.lstsq(design.T, target, rcond=None)
    if rank != degree + 1 or not np.allclose(
        design.T @ w, target, atol=1e-10, rtol=1e-10
    ):
        raise ValueError("Cannot resolve this fit reliably on this grid")
    return w


def variances(values, shots, outcomes, errors):
    """Estimate the sampling variance of each independent batch mean."""
    if errors is not None:
        if shots is not None or outcomes is not None:
            raise ValueError("Use either errors or shots with outcomes")
        e = _real(errors, "standard errors")
        if e.shape != values.shape or np.any(e < 0):
            raise ValueError("Supply one nonnegative standard error per scale")
        return e**2
    if shots is None or outcomes is None:
        raise ValueError(
            "Give shots and two known outcomes, or supply errors per scale"
        )
    support = _real(outcomes, "outcomes")
    if support.shape != (2,) or support[0] >= support[1]:
        raise ValueError("Supply two distinct outcomes in increasing order")
    low, high = support
    n = _real(shots, "shots")
    if n.shape not in ((), values.shape) or np.any(n < 2) or np.any(n != np.floor(n)):
        raise ValueError("Use integer retained counts >= 2, scalar or one per scale")
    if np.any((values < low) | (values > high)):
        raise ValueError("A measured mean lies outside the two outcome values")
    hits = n * (values - low) / (high - low)
    if not np.allclose(hits, np.rint(hits), atol=1e-6, rtol=0):
        raise ValueError(
            "Means are inconsistent with exact two-outcome counts. Check rounding, outcomes and retained shots"
        )
    if np.any((values == low) | (values == high)):
        warnings.warn(
            "Boundary count. A zero estimated variance does not imply certainty.",
            RuntimeWarning,
            stacklevel=3,
        )
    return (values - low) * (high - values) / (n - 1)


def _apply(weight, values, variance):
    return float(weight @ values), float(np.sqrt(weight**2 @ variance))


def _data(factory):
    if type(factory) not in (RichardsonFactory, LinearFactory):
        raise TypeError("Use a Mitiq RichardsonFactory or LinearFactory")
    scales = factory.get_scale_factors()
    values = _real(factory.get_expectation_values(), "measured means")
    if values.shape != (len(scales),) or len(scales) < 2:
        raise ValueError("The fit requires at least two matched scales and values")
    return scales, values


def error_bar(factory, shots=None, outcomes=None, errors=None):
    """Return this factory's point estimate and one estimated standard error."""
    scales, values = _data(factory)
    degree = 1 if type(factory) is LinearFactory else len(scales) - 1
    v = variances(values, shots, outcomes, errors)
    estimate, se = _apply(weights(scales, degree), values, v)
    native = type(factory).extrapolate(scales, values.tolist())
    if not np.isclose(estimate, native, atol=1e-9, rtol=1e-10):
        raise ValueError("Mitiq and the weight calculation disagree on this grid")
    return float(native), se


def change(factory, shots=None, outcomes=None, errors=None, low=1, high=None):
    """High-degree minus low-degree polynomial intercept, on exactly the same batches."""
    scales, values = _data(factory)
    high = len(scales) - 1 if high is None else high
    w = weights(scales, high) - weights(scales, low)
    if high <= low:
        raise ValueError("Use two different degrees with high > low")
    return _apply(w, values, variances(values, shots, outcomes, errors))


def example(repeats=20_000):
    from functools import partial

    import cirq
    from mitiq import benchmarks
    from mitiq.zne import execute_with_zne
    from mitiq.zne.scaling import fold_gates_at_random

    rng = np.random.default_rng(1)
    circuit = benchmarks.generate_rb_circuits(2, 15, seed=2)[0]  # ideal value 1
    shots, exact = 1000, []

    def executor(folded):
        noisy = folded.with_noise(cirq.depolarize(0.004))
        rho = cirq.DensityMatrixSimulator().simulate(noisy).final_density_matrix
        exact.append(float(rho[0, 0].real))
        return rng.binomial(shots, exact[-1]) / shots

    factory = RichardsonFactory([1, 2, 3])
    # The seed only makes this example repeatable. Mitiq's default folding has none.
    folding = partial(fold_gates_at_random, seed=1)
    value = execute_with_zne(circuit, executor, factory=factory, scale_noise=folding)
    print(f"Mitiq returns               {value:.3f}")
    try:
        print("Its own error estimate     ", factory.get_zero_noise_limit_error())
    except ValueError:
        print("Its own error estimate      none (ValueError)")

    value, error = error_bar(factory, shots, (0, 1))
    gain, gain_error = change(factory, shots, (0, 1))
    linear = LinearFactory([1, 2, 3])
    for scale, y in zip(*_data(factory)):
        linear.push({"scale_factor": scale}, y)
    line, line_error = error_bar(linear, shots, (0, 1))
    print(f"With a shot-noise error bar {value:.3f} +- {error:.3f}")
    print(f"Linear fit, same run        {line:.3f} +- {line_error:.3f}")
    print(f"Richardson minus linear    {gain:+.3f} +- {gain_error:.3f}")

    samples = rng.binomial(shots, exact, size=(repeats, 3)) / shots
    print(f"\n{repeats:,} repeats of the measurement: predicted / actual spread")
    rows = {"Richardson": weights([1, 2, 3], 2), "linear": weights([1, 2, 3], 1)}
    rows["difference"] = rows["Richardson"] - rows["linear"]
    for name, weight in rows.items():
        predicted = np.sqrt(np.mean(samples * (1 - samples) / (shots - 1) @ weight**2))
        print(f"  {name:11s} {predicted:.4f} / {np.std(samples @ weight):.4f}")


if __name__ == "__main__":
    example()
