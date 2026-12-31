# Error bars in Mitiq's own ZNE examples

This review covers the following notebooks in [`docs/source/examples`](https://github.com/unitaryfoundation/mitiq/tree/v1.2.0/docs/source/examples) of Mitiq 1.2.0 that run zero-noise extrapolation (ZNE) on a finite number of shots. Templates, tag pages and the unsolved copy of the summer school notebook are left out.

| Example | What the executor gives ZNE | Outcomes per shot | Error bar on the mitigated value |
|---|---|---|---|
| advanced_error_mitigation_pipeline | `MeasurementResult` | many (sum of Pauli terms) | none |
| braket_mirror_circuit | number | two | none |
| calibration-tutorial | number | two | none |
| cirq-ibmq-backends | number | two | none |
| combine_422_zne | number | two | none |
| combine_ddd_zne | `MeasurementResult` | two (one Pauli term) | none |
| combine_rem_zne | `MeasurementResult` | many (ZI + IZ) | none |
| ggi_summer_school_solved | number | two | none |
| ibmq-backends | number | two | none |
| layerwise-folding | number | two | none |
| loschmidt_echo_revival_zne | number | two | none |
| pyquil_demo | number | two | none |
| qibo-noisy-simulation | number | two | none |
| quantum_simulation_scars_ibmq | number | many (staggered magnetization) | hand-coded regression SE on individual shots |
| vqe-pyquil-demo | number | two | none |
| zne-braket-ionq | number | two | none |
| zne_logical_rb_cirq_stim | number | two | spread between trial circuits |

In this set, 14 example paths pass scalar values to ZNE and three use a `MeasurementResult`. This is a count of interfaces in examples. It cannot establish how many people want this feature or how many examples the current prototype supports.

Five scalar executors are exercised in `check_examples.py`. The others require separate review. In particular, the post-selection example needs actual surviving shot counts, the Qibo example averages three executions, and the logical benchmarking example uses a different fitting path. The scars example fits individual observations with a common-variance regression model. Other examples record spread across circuits, which answers a different question from shot noise at fixed circuits.
