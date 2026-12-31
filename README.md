# Shot-Noise Error Bars for Mitiq

**[Open the interactive demo](https://udonburo.github.io/mitiq-shot-noise-checks/Shot_Noise_Demo.html)** · Runs in your browser without installing anything.

How much did the answer change when you changed the extrapolation degree? If both answers use the same shots, their errors are correlated. This prototype estimates the standard error (SE) of the **difference** directly from the recorded measurements.

## Try the demo

Choose **Show the error bars**, then **Try trial 6**. The two trials show why a larger change can take an estimate farther from the ideal value. All data are simulated.

To use the demo offline, [download the repository ZIP](https://github.com/Udonburo/mitiq-shot-noise-checks/archive/refs/heads/main.zip), extract it and open `Shot_Noise_Demo.html` in a browser.

In [Unitary Foundation's public simulation](https://github.com/unitaryfoundation/research/blob/ff0e3c8c909e09c78cbbdbaa761c3b42eda658ab/lre/layerwise_richardson_extrapolation.ipynb), the ideal probability is 1. Each row below uses a separate cubic record. For each row, both degrees are reconstructed from that record. This is a reanalysis of the saved outputs.

| Method and trial | Degree 2 | Degree 3 | Change ± 1 estimated SE |
|---|---:|---:|---:|
| One-chunk Richardson ZNE, trial 1 | 0.789 | 0.846 | +0.0567 ± 0.0011 |
| Eight-layer LRE, trial 1 | 0.933 | 0.943 | +0.0097 ± 0.0799 |
| Eight-layer LRE, trial 6 | 0.997 | 1.216 | +0.2187 ± 0.0799 |

The one-chunk change exceeded 50 SEs in all ten trials. In nine of ten LRE trials it was below two SEs. Every LRE estimate rose, yet only four moved closer to 1. Trial 6 illustrates the largest LRE change. Extrapolated values may fall outside the physical range. A large change alone cannot establish better accuracy.

The one-chunk run used scales 1, 3, 5 and 7. The degree-2 comparison uses the first three. The other two screens compare separate and shared measurements, then show how changing the correlations between two bits changes the uncertainty of their sum.

## Why keep track of shared measurements?

In the first one-chunk trial, here are three estimates of the standard error of the **change**.

| Analysis | SE | Shots |
|---|---:|---:|
| Two estimates from the cubic record, accounting for shared shots | 0.001053 | 999,998 |
| Same record, incorrectly assuming independent estimates | 0.003127 | 999,998 |
| Separate quadratic and cubic runs in the notebook | 0.003018 | 1,999,996 |

Ignoring covariance inflated the first SE by a factor of 2.97. Across the ten one-chunk trials that factor ranged from 2.962 to 2.971. This is a comparison of two calculations on the **same data**. The third row changes the data and shot allocation. No universal savings factor follows. Run `python -S checks/which_gain.py` from the project root to see all trials.

## Fit uncertainty and shot noise

How much would the answer vary if we repeated the measurements on the same circuits? Mitiq's `LinearFactory` estimates intercept uncertainty from the scatter of the scale means around a fitted line. The [shot-noise calculation](error_bar.py) starts from the spread of outcomes **within** each scale.

Take two constructed binary records with the same observed frequencies (0.75, 0.60, 0.50) at scales 1, 2, 3. Only the sample sizes change.

| Shots per scale | Linear fit SE | Linear shot SE | Richardson fit SE | Richardson shot SE |
|---:|---:|---:|---:|---:|
| 100 | 0.03118 | 0.06898 | unavailable | 0.20344 |
| 10,000 | 0.03118 | 0.00686 | unavailable | 0.02024 |

The line has the same residuals in both records. Richardson interpolates the three means exactly, leaving zero residual degrees of freedom. Both point estimates are available. Counts let us estimate shot noise for each value and for the difference between them.

Run the [comparison](checks/compare_zne.py) from the repository root with [uv](https://docs.astral.sh/uv/).

```sh
uv run --python 3.12 checks/compare_zne.py
```

The script also checks 100,000 simulated repetitions per condition, including a control where both methods agree in root mean square. See the [results and assumptions](checks/METHODS.md#fit-uncertainty-and-shot-noise) and [17 finite-shot ZNE examples](checks/EXAMPLES.md).

## Try the scalar ZNE prototype

Use Python 3.11 or 3.12.

```sh
python -m pip install -r requirements.txt
python error_bar.py
```

The second command compares predicted SEs with 20,000 simulated repetitions. For an existing circuit and an executor that returns a raw event frequency, retain the factory after the run.

```python
from mitiq.zne import execute_with_zne
from mitiq.zne.inference import RichardsonFactory
from error_bar import error_bar, change

factory = RichardsonFactory([1, 2, 3])
execute_with_zne(circuit, executor, factory=factory)
value, se = error_bar(factory, shots=1000, outcomes=(0, 1))
delta, delta_se = change(factory, shots=1000, outcomes=(0, 1))
```

Here each scale used 1,000 independent shots. The two fits use **all three scales**. The contrast is the Richardson intercept minus the unweighted linear intercept. The notebook demo above separately reconstructs nested degree grids.

- Give the two possible single-shot outcomes explicitly. Use `(0, 1)` for an event and `(-1, 1)` for one Pauli expectation. Supply the unrounded mean and the actual retained count for each scale. A single count applies to every scale.
- Alternatively pass `errors=[...]` alone, with one SE of the mean for each independent scale. For a shot-noise interpretation these SEs must represent shot noise alone.
- A scalar and a count cannot in general identify the variance of a sum of Paulis. Keep joint counts or appropriate moments. A boundary frequency can yield a zero estimated SE even when the probability is uncertain.
- The prototype handles LinearFactory and RichardsonFactory with one fixed batch per scale and `num_to_average=1`. A factory does not reliably encode how a scalar was obtained. The caller must check these conditions.

## What changes if I switch from linear to Richardson?

A [review of the quantum scars tutorial](https://github.com/unitaryfoundation/mitiq/pull/1839#issuecomment-1565421417) raised both uncertainty and the choice of extrapolator. For a new six-qubit simulation using the tutorial’s circuit at step 11, we retained the distributions of the staggered magnetization measured at three scales. Both fits use the same 24,576 simulated shots.

| Fit | Estimate ± 1 shot-noise SE |
|---|---:|
| Linear | 0.3560 ± 0.0178 |
| Richardson | 0.7822 ± 0.1485 |
| Richardson minus linear | +0.4262 ± 0.1469 |

The ideal simulated value here is 0.7383. Linear gave the smaller SE while Richardson came closer to that value in this draw. The number of shots and the mean alone do not identify the variance of this seven-outcome observable. The check uses the score histograms. See [methods](checks/METHODS.md) for the independent density-matrix calculation and how to replay the comparison.

## Check the numbers

These commands need only Python 3.10 or later, with nothing installed. Run them inside `checks`.

```sh
python -S which_gain.py        # UF degree comparisons for all ten trials
python -S scars_pair.py        # two fits on the same 24,576 simulated shots
python -S verify.py            # all 81 LRE estimates in the notebook, and shared vs separate runs
python -S scars_error_bar.py   # the error bar in Mitiq's quantum scars tutorial
python -S test_offline.py      # all of the offline checks
```

Run these in the same folder with the requirements installed.

```sh
python test_error_bar.py       # error_bar.py against Mitiq
python test_inputs.py          # ambiguous inputs and known-outcome checks
python scars_pair.py --mitiq   # check both fits and their shared-data contrast
python compare_zne.py          # Mitiq fit SE and shot noise on the same data
python check_zne.py            # predicted vs observed spread, four circuits, 50,000 repeats each
```

`check_examples.py` and `check_scars.py` rerun Mitiq's own notebooks and need Qiskit. They execute code from the supplied notebooks. Use only a reviewed local checkout of Mitiq v1.2.0. The file headers give the commands. Pass `--smoke` to `check_examples.py` for a fast compatibility check.

[METHODS.md](checks/METHODS.md) has the formulas, sources and limits. [EXAMPLES.md](checks/EXAMPLES.md) lists Mitiq's own ZNE examples and what their executors return.

## Limits

- The error bars cover shot noise only. They leave out extrapolation bias, device drift and the choice of random folds.
- A smaller error bar doesn't mean a more accurate answer.
- All of the data here is simulated.
- The demo and checks include LRE, missing-pattern and joint-count examples. An end-to-end recorder for users' own runs and general LRE support remain future work.

## Credits

Aoi Kawasaki. [GPLv3](COPYING). AI tools (ChatGPT, Codex and Claude) wrote much of the code and text. The UF and Amazon Braket numbers come from public notebooks, credited in [METHODS.md](checks/METHODS.md). This is an independent project, not endorsed by Unitary Foundation or Amazon.
