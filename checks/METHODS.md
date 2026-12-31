# Reproduction notes

Run the commands on this page inside this folder.

## How large is the change relative to shot noise?

`python -S which_gain.py` uses the ten separate cubic records for each method, reconstructing both degrees within each record. The one-chunk scale factors are 1, 3, 5 and 7. Mitiq’s default grid is 1, 2 and 3. The shot counts are 999,998 per one-chunk record and 999,972 per eight-layer record. The original notebook reports variability across trials. Here the SE is conditional on the observed measurement design within a trial.

The absolute ratios of change to SE range from 51.0 to 54.6 for one chunk and from 0.09 to 2.74 for LRE. The LRE change was below two SEs in nine trials. Across ten independent LRE trials the mean change is +0.0994 ± 0.0253, about 3.9 SEs. For LRE, degree 3 was closer to the ideal in trials 1, 4, 9 and 10. Trial 6 had the largest change and overshot the known target. This is a description of one simulated circuit. The two-SE reference is illustrative and does not select a degree.

## Checking the covariance calculation

For the same one-chunk record, the quadratic weights are (15/8, −5/4, 3/8, 0) and cubic weights are (35/16, −35/16, 21/16, −5/16) at scales 1, 3, 5, 7. With batch mean variances v and weights a, b, use Σ(b − a)²v. Omitting the cross term would instead give Σ(a² + b²)v. The SE ratio is the square root of their variance ratio, with the omitted-covariance calculation in the numerator. The first trial gives 0.0031273033 / 0.0010534375 = 2.968665. The positive covariance in these trials makes the paired SE smaller. This need not hold for other contrasts.

The “Separate runs” column in `which_gain.py` uses fresh quadratic data from the notebook with a different shot allocation. It estimates Σa²v₂ + Σb²v₃ before taking the square root. The regression test checks all ten one-chunk ratios from the weights above. The LRE branch has a different ratio.

## Fit uncertainty and shot noise

Run `python compare_zne.py` in this directory with the pinned requirements. The check uses the public Mitiq 1.2.0 factories and calls the prototype on the **same** inputs. It never contacts a quantum backend.

**A. Hold the scale means fixed.** In Mitiq 1.2.0, [`shot_list` reaches the execution callback](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/inference.py#L576-L596). [`reduce()`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/inference.py#L471-L492) passes the scales and means to the fit. With three distinct scales, [the linear fit](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/inference.py#L846-L864) estimates the intercept SE from the [residual-scaled parameter covariance](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/inference.py#L141-L176). [Richardson](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/inference.py#L915-L920) fits a quadratic through those three means. The zero-noise estimate is defined, but the SE is `None` in the full output and [the error getter](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/inference.py#L258-L270) raises `ValueError`. Treating this as zero uncertainty would be incorrect.

**B. Repeat the measurements.** Draw independent binomials at scales 1, 2, 3, with either 100 or 10,000 shots at each scale. Each row summarizes 100,000 draws of the linear intercept. The two SE columns report the square root of the mean estimated variance. The sample SD uses the observed intercepts across draws. The last column uses the known binomial probabilities.

| Success probabilities | Shots per scale | RMS fit SE | RMS shot SE | Sample SD | Analytic SD |
|---|---:|---:|---:|---:|---:|
| 0.75, 0.60, 0.50 | 100 | 0.079907 | 0.068637 | 0.068407 | 0.068638 |
| 0.75, 0.60, 0.50 | 10,000 | 0.031993 | 0.006864 | 0.006851 | 0.006864 |
| 0.60, 0.60, 0.60 | 100 | 0.074868 | 0.074838 | 0.074901 | 0.074833 |
| 0.60, 0.60, 0.60 | 10,000 | 0.007459 | 0.007483 | 0.007447 | 0.007483 |

For this grid, let D = y₁ − 2y₂ + y₃ for the observed frequencies. The residual sum of squares is D²/6, with one residual degree of freedom. The linear intercept's fit variance is 7D²/18. Curvature in the mean response contributes even as sampling noise decreases. With a flat response and equal batch sizes both variance estimates agree in expectation. Adding the two variances can double-count sampling noise.

The script evaluates these formulas in batches. It checks the first eight draws per condition against both Mitiq factories and the prototype, including the paired difference. The observed SD and RMS shot SE must each agree with the analytic SD to within 1.5% for the two intercepts and their difference. The RMS fit SE has its own analytic target. The seeds and tolerance are fixed in the script.

**C. Check the saved six-qubit example.** Fitting a line through the three scale means gives a fit SE of 0.051237 for the intercept. Using the [score histograms](scars_pair.csv) gives a shot SE of 0.017784 for that same estimate. The tutorial's separate regression on individual shots has a different residual model. The script also constructs two alternative histograms that preserve the three exact means and shot counts. Their estimated shot SEs for Richardson minus linear are 0.052683 and 0.326423. The saved simulation gives 0.146893. The constructed records demonstrate the information lost by storing only a multivalued average and its sample size. They make no claim about the likelihood of either record on that circuit.

**D. Check the UF degree comparison.** For each of ten one-chunk records, the script replays both Richardson grids and checks the paired difference against the rational calculation above. The two fits share three batches. Individual fit covariances alone would not specify the cross-covariance between these estimates.

## Two fits from one quantum scars record

The [review of PR 1839](https://github.com/unitaryfoundation/mitiq/pull/1839#issuecomment-1565421417) raised the choice of fitting function and the interpretation of error bars. This check follows the [six-site tutorial](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/quantum_simulation_scars_ibmq.md#L365-L406) at time step 11. It is a new local Aer simulation. The original experiment and the displayed example’s sample were not used.

- `python -S scars_pair.py` reads the bundled score histograms. `scars_pair.csv` gives the scale and counts for each score k/6 with k from −6 to 6 in steps of two. Only this observable can be recovered from these histograms. Full six-bit strings are unnecessary for this question.
- `python scars_pair.py --mitiq` checks both Mitiq factory results and the prototype’s contrast against a separate calculation using rational coefficients. The three independent batches have 8,192 shots each at scales 1, 1.25 and 1.5. The intercept weights are (17/6, 1/3, −13/6) for linear and (15, −24, 10) for Richardson. For a batch with empirical first and second moments m and q, the estimated variance of the mean is (q − m²)/(n − 1). The script supplies its square root to the prototype. For the contrast, subtract the weight vectors before squaring their entries.
- To regenerate, install the optional Qiskit dependencies described below and run `python scars_pair.py --simulate /path/to/mitiq/docs/source/examples`. The script verifies the v1.2.0 source digest and runs only selected cells for the imports, simulator, observable and circuit. Direct Aer jobs replace the runtime sampler. Local folding uses seeds 27–29, the simulator uses 6260–6262, and the transpiler seed is 27. Different library builds can affect simulated counts. The script reports whether the histograms match.
- A noiseless statevector gives 0.738336. For the same noisy folded circuits a density matrix gives a population contrast of 0.383337 and a sampling SD of 0.146280. One finite sample gave +0.426249 with an estimated SE of 0.146893. This checks one example of inference for fixed circuits. Extrapolation bias remains.

## A separate check of the tutorial’s regression formula

The [source for the quantum scars example](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/quantum_simulation_scars_ibmq.md#L436-L479) takes the square root of the residual standard error a second time. Under the example’s ordinary least-squares model with common variance, the unrounded SE of the intercept can be estimated from the [displayed value](https://mitiq.readthedocs.io/en/stable/examples/quantum_simulation_scars_ibmq.html) of 0.026. Using the example design gives about 0.0171 (roughly 0.0164 to 0.0177 accounting for rounding). This is an inference from the displayed number. The original individual shots were unavailable. A regression SE need not equal a shot-noise SE.

`python -S scars_error_bar.py` tests synthetic data. `check_scars.py` uses the reviewed v1.2.0 tutorial cells and Qiskit Aer, conditioning on each folded circuit in a new simulation. Across 41 points the ratio of the example SE to the calculated sampling SD had a median of 1.56 in one run. With the extra square root removed, ratios ranged from 0.99 to 1.02. Folds vary. This agreement is specific to this example.

## Mitiq examples

[EXAMPLES.md](EXAMPLES.md) describes a set of 17 examples. `check_examples.py` uses five unmodified local example executors. It checks point estimates against Mitiq and can compare RMS predicted SE to the sample SD across repeated measurements of the same folded circuits. The default repetition counts are 200, 600, 200, 200 and 100. Sampling noise and folding affect the results. The `--smoke` option skips the spread comparison. These optional checks used Qiskit 2.3.0, qiskit-aer 0.17.2 and qiskit-ibm-runtime 0.41.1.

## Scope

The examples use preset linear combinations of batch means. A batch is an acquisition of a fixed circuit and readout. Two identical circuits run twice yield independent batches in this model. Referencing the very same observations twice creates covariance. If multiple terms are measured in one shot, form their weighted sum per bit string before taking a sample variance. The joint counts suffice for a fixed score. A mean and a shot count can suffice for a binary observable with known support. Marginal means generally do not suffice for a sum.

The calculations condition on independent batches of i.i.d. shots, fixed allocations and realized circuits. All-zero or all-one frequencies can give zero estimated variance without implying certainty. One shot is insufficient for a sample variance. Adaptive fitting, confidence statements after selecting a degree and drift across jobs need additional assumptions.

## Checks using Mitiq

- For the two constructed histograms in `joint.py`, Mitiq receives synthetic MeasurementResult objects. Each callback supplies a fresh histogram. The test checks the mitigated means and separately compares the SE from compressed counts against the sample variance of the expanded shot scores.
- For the UF single-variable grid, `uf_zne.py` matches all 30 printed outputs, independently evaluates the Lagrange weights at zero and checks the per-scale counts. The optional Mitiq test uses RichardsonFactory. For the eight-layer grid it uses an eight-moment placeholder circuit only to obtain Mitiq's vector order and weights, then checks lre.combine_results against the reconstruction. Neither check reruns the original quantum simulation.
- A separate call to Mitiq's [unmodified ZNE entry point](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/zne/zne.py#L69-L116) compares its result to the weighted means captured by the executor. The exact positions of random folds can vary. It tests reconstruction, not the distribution across folds.
- In the reproducible suite, the Ramsey, Bell, GHZ echo and rotation echo circuits use local random folding with seed 27, ideal readout and Cirq depolarization of 0.004 per qubit after each moment. The all-zero probabilities come from a density-matrix simulation. Mitiq's scales (1, 2, 3) give Richardson weights (3, −3, 1) and unweighted linear intercept weights (4, 1, −2)/3. Both fits use the same batches. Their difference uses the difference of the two weight vectors. The sample file `zne.csv` is the seeded Ramsey case.
- Shot vectors are (1,000, 1,000, 1,000) and (1,600, 900, 500). For circuit index i and allocation index j, both zero-based, seeds are 501 + 2i + j for one draw and 1001 + 2i + j for the repeated draws. Draws are independent binomials, holding each probability fixed. For each of the 24 checks, compare the root mean square of 50,000 estimated SEs with the sample SD (divisor 49,999) of those estimates, and compare that SD with the analytic SD. Both relative discrepancies must be below 5%. The largest |RMS(SE)/SD − 1| in the reference run was 0.617%. Monte Carlo error varies with the draw. This is a controlled model check, not evidence of hardware performance.
- Mitiq's point estimate is usable even when an interpolating fit has no residual degrees of freedom to estimate fit covariance. A residual-based fit error and a shot-noise SE answer different questions. These checks do not change Mitiq's inference API.

## What if the total shot budget is held fixed?

`python -S budget.py` is an optional model calculation for the eight-layer degree contrast. Pool hits and trials from the ten quadratic and ten cubic runs wherever scale vectors coincide, assuming stationary Bernoulli probabilities. For a pattern with estimated event probability p and coefficient c, let t = |c|√[p(1−p)]. The model variance is Σ t²/n. For separate runs the terms from each run enter individually. For reuse, c is the difference of the two coefficients at the pattern.

Under equal per-shot costs the minimum continuous SE at budget B is Σt / √B, attained by allocating shots proportional to t. The code checks an integer rounding by verifying that no one-shot transfer can improve the allocation. Diminishing marginal variance reduction ensures the check suffices here. These allocations use a fitted model that an experimenter does not know in advance.

| Model at 999,972 shots | SE of cubic minus quadratic |
|---|---:|
| Separate, preserving original proportions | 0.150176 |
| Separate, tuned for the difference | 0.127705 |
| Shared, original cubic allocation | 0.079903 |
| Shared, tuned for the difference | 0.078994 |

The continuous shot ratios required to match precision depend on the allocation. They are 3.532 for the original proportions, 2.554 with optimized separate runs versus the original cubic allocation, and 2.614 with both optimized. They describe a model, not measured resource savings.

## UF multivariate reconstruction

In the [UF simulation](https://github.com/unitaryfoundation/research/blob/ff0e3c8c909e09c78cbbdbaa761c3b42eda658ab/lre/layerwise_richardson_extrapolation.ipynb), a four-qubit GHZ preparation is followed by its inverse. The observable is the all-zero event. In the degree sweep, there are 8 effective layers, odd scales, 10 trials per degree and separate shot allocations. The cubic allocation covers all 45 quadratic patterns plus 120 more.

| Quantity | Two separate runs | Reuse cubic data |
|---|---:|---:|
| LRE shots per degree comparison | 1,999,966 | 999,972 |
| Pattern executions | 210 | 165 |
| Mean estimated SE of degree 3 minus 2 | 0.106188 | 0.079903 |
| Mean estimated SE of degree 2 alone | 0.024356 | 0.027603 |
| Sample SD of the ten differences | 0.100857 | 0.070483 |

Separate runs use the independent quadratic and cubic branches (999,994 and 999,972 shots), paired by trial index. The shared design uses exactly the same cubic data, computing the lower degree from its subset with its original counts. The two designs therefore overlap. Only the LRE branches are included in the shot budget. The unmitigated and single-variable branches are accounted for separately from this table.

The mean SE is the arithmetic mean of ten within-trial estimates. The sample SD uses divisor nine. The former was smaller for the shared difference in all ten comparisons, while the quadratic estimate on its own became less precise. The comparison does not hold total shots fixed, and it does not compare all possible allocations. Nothing here establishes a universal gain, a reduction in absolute error, or that either degree is optimal. If both runs are already available, both may be informative.

In trial 1 the shared cubic minus quadratic result is +0.009692 ± 0.079898 (one estimated shot-noise SE). The quadratic minus linear result is +0.117828 ± 0.021629. Extrapolated point estimates can lie outside [0,1]. Estimates are never clipped. Removing each row in turn from the first cubic file leaves three, two, one or zero original estimates and their SEs available in 120, 36, 8 and 1 cases respectively. These are counts of possible deletions for fixed weights. They do not describe failure rates.

## Calculation

For a batch of n independent binary shots with h all-zero outcomes, let p = h/n. The estimated variance of its sample mean is v = p(1−p)/(n−1). With degree weights a and b, a shared batch contributes (b−a)²v to the estimated variance of the difference. Independent batches contribute b²v₃ + a²v₂ even if their circuits are identical. Sum over independent batches and take the square root. A single shot supplies no sample variance. A sample of identical outcomes can give a zero estimate without establishing certainty. The displayed bars exclude device drift, calibration uncertainty and extrapolation bias. There is no claim of confidence coverage or post-selection validity.

For a vector of scales 1 + 2kᵢ in L dimensions, let r = Σ kᵢ. Its weight at degree d is zero for r > d, and otherwise binom(d + L/2, d − r) × ∏ binom(−1/2, kᵢ). The implementation uses rational arithmetic and checks interpolation on all required monomials. See the [original LRE work](https://arxiv.org/abs/2402.04000), [Mitiq's coefficient implementation](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/lre/inference/multivariate_richardson.py) and [LaRose et al., Appendix C](https://arxiv.org/abs/2203.05489). The statistical rule is established.

The [Braket Mitiq example](https://github.com/amazon-braket/amazon-braket-examples/blob/a67a87814ee64efc939d2fe5445257a06b65fce8/examples/error_mitigation/on_mitiq/2_Zero_noise_extrapolation_with_mitiq.ipynb) uses a local noisy simulator, two chunks, multiplier one, a Pauli Z observable and 10,000 shots per circuit. Six means appear in the output. In [Mitiq pattern order](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/mitiq/lre/multivariate_scaling/layerwise_folding.py#L99-L145), the linear weights are (2, −1/2, −1/2, 0, 0, 0) and the quadratic weights are (3, −3/2, −3/2, 3/8, 1/4, 3/8). For a ±1 sample mean z the estimated variance is (1−z²)/(n−1). The reported quadratic value 0.698475 is recovered. The inferred linear result is 0.709600. The difference is −0.011125 ± 0.013912. This is a new conditional calculation from their printed values. Their example does not report this paired uncertainty.

## Source and integrity checks

The included UF tables are numeric transformations of saved text outputs. The reconstruction uses h = round(n × printed frequency) and checks h/n against every printed frequency. This recovers event counts, not full bit strings. When source files are available, download the original bytes from [UF](https://raw.githubusercontent.com/unitaryfoundation/research/ff0e3c8c909e09c78cbbdbaa761c3b42eda658ab/lre/layerwise_richardson_extrapolation.ipynb) and [Amazon Braket](https://raw.githubusercontent.com/amazon-braket/amazon-braket-examples/a67a87814ee64efc939d2fe5445257a06b65fce8/examples/error_mitigation/on_mitiq/2_Zero_noise_extrapolation_with_mitiq.ipynb) as uf.ipynb and braket.ipynb. Do not resave them in a notebook editor. This optional command verifies the pinned files using their digests and compares the embedded inputs without running any notebook code.

~~~sh
python -S verify.py --uf uf.ipynb --braket braket.ipynb --csv new_results.csv
python -S uf_zne.py --uf uf.ipynb
~~~

The CSV destination must be new. Compare it with `by_trial.csv`. The archive also contains the following files.

- `counts.csv`, `references.csv` and `reconstructed.csv` for 81 LRE point estimates (30 degree-sweep, 1 chunked and 50 random-circuit trials). Maximum absolute discrepancy is below 2e-12. This verifies reconstruction of point estimates only.
- `comparison.csv` lists original per-degree statistics. `check_archive.py` compares saved tables and checks one-shot, boundary and missing-pattern behavior.
- `drop_one.py` and `drop_one.csv` cover all 165 single deletions. The program can also print the table with `python -S drop_one.py --csv`.

The separate [Mitiq Discussion #3277](https://github.com/unitaryfoundation/mitiq/discussions/3277) contains executable simulation code for a different GHZ observable with two groups of Pauli terms. Its 70 versus 100 executions must not be mixed with the budget above.

## Credits

Source research and examples belong to their respective authors. The UF data are derived from the simulation notebook accompanying Vincent Russo and Andrea Mari's LRE paper at commit ff0e3c8c909e09c78cbbdbaa761c3b42eda658ab. Braket numbers are from the Amazon Braket examples at a67a87814ee64efc939d2fe5445257a06b65fce8. No third-party notebooks are bundled. No endorsement is implied. Original check scripts and documentation prepared with generative AI assistance. The original scripts and this documentation use GPL-3.0-only. The source repositories provide their own terms for [UF](https://github.com/unitaryfoundation/research/blob/ff0e3c8c909e09c78cbbdbaa761c3b42eda658ab/LICENSE) and [Braket](https://github.com/amazon-braket/amazon-braket-examples/blob/a67a87814ee64efc939d2fe5445257a06b65fce8/LICENSE).

## What is present in UF's separate stress-test CSV files?

The two public snapshots linked from [research PR 29](https://github.com/unitaryfoundation/research/pull/29) include 424 and 415 finite numeric rows at positive degree. Both files store a scalar result and metadata. Neither CSV contains per-pattern counts. This describes their public schema only. No inference is made about the authors' other records, shot counts or use of error bars.

Save unchanged copies of [QFT](https://raw.githubusercontent.com/unitaryfoundation/research/4f7f1f997ce97ea5cb59278c7b1b257fda574e7b/mitiq-stress-test/results/qft-4_02-06-25_results.csv) and [Heisenberg](https://raw.githubusercontent.com/unitaryfoundation/research/4f7f1f997ce97ea5cb59278c7b1b257fda574e7b/mitiq-stress-test/results/square-heisenberg-4_02-06-25.csv) to run the optional schema check.

~~~sh
python -S check_sweeps.py qft.csv heisenberg.csv
~~~
