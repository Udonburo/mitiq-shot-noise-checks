# Error bars in finite-shot ZNE examples

Of the 17 Mitiq 1.2.0 examples reviewed here, **15 show no uncertainty bar on the mitigated result**. The quantum scars example uses both a hand-coded regression SE and repeated runs. The logical benchmarking example shows the standard deviation across trial circuits.

This is a source review of [the examples directory](https://github.com/unitaryfoundation/mitiq/tree/v1.2.0/docs/source/examples). Count one file per example illustrating finite-shot sampling and zero-noise extrapolation (ZNE), including lower-level extrapolation calls. Exclude templates, index pages, the unsolved exercise, and exact expectations computed from a state or density matrix. A distance from the ideal value is an accuracy measure. It does not count as an uncertainty bar. The review does not require executing all the notebooks.

| Example | Sampled executor output | Possible score values per shot | Error bar on the mitigated value |
|---|---|---|---|
| [`advanced_error_mitigation_pipeline`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/advanced_error_mitigation_pipeline.md?plain=1) | `MeasurementResult` | two (bitstring projector) | none |
| [`braket_mirror_circuit`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/braket_mirror_circuit.md?plain=1) | number | two | none |
| [`calibration-tutorial`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/calibration-tutorial.md?plain=1) | number | two | none |
| [`cirq-ibmq-backends`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/cirq-ibmq-backends.md?plain=1) | number | two | none |
| [`combine_422_zne`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/combine_422_zne.md?plain=1) | number | two | none |
| [`combine_ddd_zne`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/combine_ddd_zne.md?plain=1) | `MeasurementResult` | two (one Pauli term) | none |
| [`combine_rem_zne`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/combine_rem_zne.md?plain=1) | `MeasurementResult` | three (ZI + IZ) | none |
| [`ggi_summer_school_solved`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/ggi_summer_school_solved.md?plain=1) | number | two | none |
| [`ibmq-backends`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/ibmq-backends.md?plain=1) | number | two | none |
| [`layerwise-folding`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/layerwise-folding.md?plain=1) | number | two | none |
| [`loschmidt_echo_revival_zne`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/loschmidt_echo_revival_zne.md?plain=1) | number | two | none |
| [`pyquil_demo`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/pyquil_demo.ipynb) | number | two | none |
| [`qibo-noisy-simulation`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/qibo-noisy-simulation.md?plain=1) | number | two | none |
| [`quantum_simulation_scars_ibmq`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/quantum_simulation_scars_ibmq.md?plain=1) | number | seven (staggered magnetization) | regression SE and repeated runs |
| [`vqe-pyquil-demo`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/vqe-pyquil-demo.ipynb) | number | two | none |
| [`zne-braket-ionq`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/zne-braket-ionq.md?plain=1) | number | two | none |
| [`zne_logical_rb_cirq_stim`](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/zne_logical_rb_cirq_stim.md?plain=1) | number | two | spread between trial circuits |

In this set, 14 sampled executors return numbers and three return `MeasurementResult` objects. An example may convert these records to a scalar before fitting. This is a count of interfaces in examples. It cannot establish how many people want this feature or how many examples the current prototype supports.

Five scalar executors are exercised in [`check_examples.py`](check_examples.py). The others require separate review. In particular, the post-selection example needs actual surviving shot counts, the Qibo example averages three executions, and the logical benchmarking example uses a different fitting path.

The [quantum scars regression](https://github.com/unitaryfoundation/mitiq/blob/v1.2.0/docs/source/examples/quantum_simulation_scars_ibmq.md?plain=1#L436-L479) uses individual shots and a common-variance assumption. [PR #3284](https://github.com/unitaryfoundation/mitiq/pull/3284) addresses the extra square root in that example. The [factory comparison](METHODS.md#fit-uncertainty-and-shot-noise) fits the three scale means and separately propagates sampling variation from counts.
