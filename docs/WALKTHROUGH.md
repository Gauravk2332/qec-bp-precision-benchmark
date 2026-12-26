# From a noisy quantum circuit to a decoder benchmark

This walkthrough is for readers with a programming or algorithms background. You do not need to know quantum error correction to follow the experiment.

## 1. The problem

Quantum computers make errors. A surface code spreads one logical qubit across multiple physical qubits and repeatedly measures checks that reveal clues about errors without directly measuring the encoded information. Those clues are called a **syndrome**. In the detector representation used here, a bit tells us whether a check outcome changed in an unexpected way.

The classical decoder has to work out a plausible error pattern from those clues. Even a good guess can be wrong in a way that changes the logical information. And if a decoder cannot find a valid correction in its allotted iterations, that is a failure too.

A tiny classical analogy helps. Suppose three bits have unknown errors e1, e2 and e3, and we observe two parity checks:

    s1 = e1 XOR e2
    s2 = e2 XOR e3

| Error pattern | Observed checks |
| --- | --- |
| 010 | 11 |
| 101 | 11 |

Both patterns explain the same observations. If a single error is more likely than two errors, the decoder would normally prefer 010. Real quantum surface-code decoding has many more possible error mechanisms and checks; the same ambiguity is why decoding is an inference problem, not just an inverse function.

## 2. How belief propagation works

Represent the checks and candidate errors as a bipartite graph:

```text
candidate errors      measured parity checks
      e1 ------------- s1
      e2 ------------- s1
      e2 ------------- s2
      e3 ------------- s2
```

Belief propagation (BP) sends numbers along these edges. Error nodes describe how likely a particular error is; check nodes tell neighbouring errors how well they explain the observed parity. Messages are typically represented using log-likelihood ratios. The sign indicates which bit value is favoured; the magnitude conveys confidence.

In normalized min-sum BP, a check message uses the signs and smallest magnitudes of other incoming messages, adjusted by the observed parity and a normalization factor. The variable nodes combine their prior and incoming messages. After each iteration, the decoder forms a candidate correction and checks its syndrome. BP can fail to converge, particularly on graphs with cycles.

## 3. The question we test

High-performance decoders repeatedly read and write large message arrays. It is natural to ask if those messages really need 32-bit floating-point storage.

- FP32 stores each edge message in four bytes.
- INT8 stores a quantized integer in one byte.

The two modes use the same clipping limit, matching normalized min-sum algorithm and floating-point arithmetic for accumulation. The difference is how the edge messages are stored between calculations.

For example, the INT8 quantizer uses scale 6: a clipped value of 1.2 becomes round(7.2) = 7, and is represented on readback as 7/6 ≈ 1.167. The stored value approximates the original, while arithmetic is still floating-point. This is not a full integer-arithmetic decoder.

Does rounding change decoding behaviour? The motivation is inspired by [GPU decoder research](https://arxiv.org/abs/2610.28867), but the present experiment studies a much narrower question on a CPU.

## 4. What actually happens in an experiment

1. Stim generates a rotated-memory-Z surface-code circuit and its detector error model.
2. A noisy circuit sample provides a detector bit vector and a logical-observable bit.
3. Both decoders receive exactly the same detector sample, graph and prior noise probabilities.
4. Run normalized min-sum BP, with factor 0.75, a maximum of 32 iterations, and clipping at ±20. Save each mode's proposed correction and convergence status.
5. Independently check whether the correction matches the observed syndrome and whether its logical parity matches the saved observable.
6. Compare the outcomes on the same paired samples.

The main setting uses distance 3, three rounds and circuit-noise parameters of 0.003. The graph has 24 detectors, 219 candidate mechanisms and 564 edges. There are pilot, confirmation, replication and sensitivity runs; 191,000 distinct circuit samples in total. Some diagnostic and replay runs reuse samples, so they are not counted as new evidence.

This is classical post-processing of simulated quantum circuits. The logical-observable bit is used for evaluation, not supplied to the decoder as an answer.

## 5. Reading the result

The initial confirmation used 10,000 paired shots. FP32 had 426 all-shot failures; INT8 had 377.

| Mode | Failure | Success |
| --- | ---: | ---: |
| FP32 | 426 (4.26%) | 9,574 |
| INT8 | 377 (3.77%) | 9,623 |

Then three independent 50,000-shot replications produced the following pooled results.

| Mode | Failures / 150,000 |
| --- | ---: |
| FP32 | 6,577 (4.3847%) |
| INT8 | 5,796 (3.8640%) |

That is a difference of 0.5207 percentage points, or approximately 11.9% fewer all-shot failures relative to FP32 at this one setting. The outcome is primarily a difference in BP convergence: 850 of the 908 FP32-only failures in the replication were nonconvergence. It does not demonstrate a general improvement in logical error probability.

![Sensitivity and paired intervals](../results/robustness/robustness_forest.png)

The higher-noise exploratory run actually favoured FP32 (10.94% vs 11.43% failure). This is a useful result, not a nuisance to hide: precision choices depend on the workload. The distance-5 and lower-noise runs are also exploratory.

**Memory:** an INT8 message array uses a quarter of the FP32 payload. This is an exact storage-size comparison, excluding all other arrays and temporary buffers. We did not measure whole-process memory, GPU throughput, or decoding acceleration.

## 6. Try it yourself

Start with the [10,000-shot result](../results/confirmatory/summary.json). You can inspect saved outcomes in [per_shot.csv](../results/confirmatory/per_shot.csv), and the archived circuit in [circuit.stim](../results/confirmatory/circuit.stim).

For a full rerun, follow the [installation guide](../README.md#reproduce-python-311). The two main scripts are:

- [verify_results.py](../verify_results.py): recompute the reported metrics from saved samples and correction vectors.
- [replay_saved.py](../replay_saved.py): rerun the decoders on canonical saved inputs.

Use the saved inputs for exact replay. A new simulation from the same seed may produce a different sample stream on another system.

If you want to explore the implementation, start in [src/qec_bp](../src/qec_bp/), then read the [technical report](../REPORT.md) and [independent review](../FINAL_REVIEW.md). The contribution record is in [ATTRIBUTION.md](../ATTRIBUTION.md).

## 7. Where this could go next

A natural next experiment is to test whether the convergence effect survives a more complete decoder with post-processing, whether it changes under additional noise models, and whether lower storage precision improves actual end-to-end timing or device memory. These are future questions, not results established by this repository.

The central lesson is simple: before optimizing a quantum decoder for a particular machine, test how numerical choices affect correctness under controlled inputs.
