# Precision-sensitive message passing for surface-code quantum error correction
**Preliminary CPU validation study | December 2026**

**Question.** Does fixed-point storage of both message directions in normalized min-sum BP change decoding outcomes on identical small circuit-level surface-code workloads? Inspired by Markidis, Pennati and Peng (arXiv:2610.28867); this is not Relay-BP/OSD, GPU performance, novel decoder research, or a reproduction of the authors' full system.

**Method.** Stim rotated-memory Z, distance 3, 3 rounds, all four circuit noise probabilities 0.003, 24 detectors, 219 error mechanisms, 564 Tanner-graph edges. FP32-clipped versus INT8 clipped ±20, quantization scale 6 and ties-to-even, FP32 beliefs and accumulation, normalized min-sum factor 0.75, 32 iterations. Both modes see identical saved syndromes and logical observables. Unclipped FP32 separately verified against ldpc. All-shot failure counts nonconvergence, invalid corrections or wrong observable parity. The frozen 1,000-shot pilot (seed 2333) and predeclared 10,000-shot confirmatory run (seed 2334) are separate.

| Confirmatory (10,000 shots) | FP32 clipped | INT8 |
|---|---:|---:|
| Valid convergence | 9,612 (96.12%) | 9,647 (96.47%) |
| Nonconvergence | 388 | 353 |
| Logical errors among valid | 38 / 9,612 | 24 / 9,647 |
| Overall failure | 426 (4.26%) | 377 (3.77%) |
| Mean / p99 iterations | 1.954 / 32 | 1.856 / 32 |
| Stored message array payload | 45,120,000 bytes | 11,280,000 bytes |

**Outcome.** The pilot had 43 versus 41 failures (4 discordant pairs, underpowered). The confirmatory run had 58 FP32-only versus 9 INT8-only failures. Paired difference (INT8 minus FP32) = -0.49 percentage points, paired bootstrap 95% interval [-0.65, -0.34] percentage points, exact McNemar p=6.81e-10. This is an observed effect under one fixed workload, not a general superiority claim. The allocated edge-message arrays are four times smaller; this excludes graph, temporary arrays, inputs and measured process memory. CPU timing was not designed as a performance benchmark.

**Correctness.** Eleven unit tests cover DEM parsing, exact sampled detector and observable parity, enumerated nondegenerate controls, quantizer endpoints/ties, fixed variables, nonconvergence and failure accounting. Unclipped FP32 and ldpc agreed exactly on all 1,000 pilot and 10,000 confirmatory correction vectors, convergence flags and normalized iteration counts. ldpc 2.4.1 can report the preceding iteration counter on a reused decoder's zero-syndrome early return; raw and normalized values are both retained, with a regression test. Initial pilot results before this reporting-only correction remain archived, with no change in outcomes. Independent verifier recomputes syndrome and logical parity using saved correction arrays, checks CSV and summary, and reproduces the paired counts. No tuning after results.

**Limitations.** Only d=3, one noise point and one code family, no OSD or Relay, no hardware arithmetic or GPU acceleration. Many failures are nonconverged. Quantized storage is emulated with higher-precision accumulation. Confidence statements are specific to paired samples from this circuit and settings. Other code distances, noise models or decoders may disagree.

**Contribution and review.** The project owner selected and scoped the question and requested supplementary validation. ChatGPT implemented and executed the experiment; Claude independently reviewed the design, code and results. The owner's personal rerun and hand verification have not been recorded. Code, data and verification tools are provided for external scrutiny, not as a claim of independently authored research.

**Reproduction.** See README.md, requirements-lock.txt (full pinned environment), configs/pilot.json, results/pilot_validated and results/confirmatory. Run `python verify_results.py results/confirmatory` with the pinned environment. Original paper: https://arxiv.org/abs/2610.28867 ; Stim API: https://github.com/quantumlib/Stim/wiki/Stim-v1.13-Python-API-Reference ; ldpc: https://software.roffe.eu/ldpc/ldpc/bp_decoder.html .


**Clean-environment verification.** Created a clean Python 3.11 virtual environment, installed pinned packages and captured full dependency lock; all 11 tests passed again and a repeat of the 1,000-shot pilot had matching sample hash, counts and reference agreement. The archive verification additionally compares all saved correction vectors and non-timing summary values.

## Final review interpretation
The main effect is convergence-dependent, not proven logical-accuracy improvement. In the independent 150k-shot replicates, 850/908 FP32-only and 126/127 INT8-only failures were nonconvergence. Common clipping isolates storage/rounding and clipped/unclipped FP32 correction outputs were identical; intermediate clipping behavior is not proven absent. Plain BP nonconvergence is analogous to the post-processing trigger in Markidis et al.; whether this effect survives Relay-BP/OSD is unknown. All repeated results and the higher-noise reversal are in the robustness addendum. Sensitivities are exploratory; no multiplicity correction. Use canonical saved arrays, not the seed alone, for cross-platform exact reproduction. Claude independently re-decoded 30,000 saved shots on Linux and verified all result folders, tests and original archive hashes; local original archive hashes also match. The owner's personal rerun and hand verification remain unrecorded.
