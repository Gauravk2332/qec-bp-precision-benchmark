# Precision-sensitive message passing for surface-code quantum error correction

A reproducible **CPU simulation benchmark** comparing FP32 and quantized INT8 edge-message storage in normalized min-sum belief propagation (BP). Inspired by [arXiv:2610.28867](https://arxiv.org/abs/2610.28867). No claim of a new decoder, GPU speedup, full Relay-BP/OSD replication, or real quantum-hardware execution.

## Start here

**New to quantum error correction?** Read [the illustrated walkthrough](docs/WALKTHROUGH.md) first. It explains why the benchmark exists, how syndromes and belief propagation work, what FP32 and INT8 represent, and how to read the measured results. The quick takeaway: smaller stored messages can change convergence, so validate correctness before optimizing a decoder.

## Main results

Both modes decode the same circuit-level detector samples, with the same graph, priors, clipping, min-sum scaling, iteration cap and FP32 accumulation. Only the stored edge-message representation differs.

| Workload | Paired shots | FP32 all-shot failure | INT8 all-shot failure |
|---|---:|---:|---:|
| d=3, p=.003, confirmatory | 10,000 | 4.26% | 3.77% |
| d=3, p=.003, three supplementary replicates | 150,000 | 4.3847% | 3.8640% |
| d=3, p=.001 (exploratory) | 10,000 | 0.69% | 0.71% |
| d=3, p=.005 (exploratory) | 10,000 | 10.94% | 11.43% |
| d=5, p=.003 (exploratory) | 10,000 | 20.98% | 20.24% |

At the pooled main setting the paired difference (INT8 minus FP32) was -0.5207 percentage points (95% paired bootstrap interval -0.5627 to -0.4787 pp; exact McNemar p < 1e-100). The effect primarily reflects **plain BP convergence**, not proven improvement in conditional logical accuracy. The higher-noise reversal is important; there is no universal advantage. Supplementary replications were planned after observing the initial effect; sensitivity runs are exploratory and not multiplicity-adjusted.

![Robustness results](results/robustness/robustness_forest.png)

The 191,000 independently generated circuit samples include 1,000 pilot, 10,000 confirmatory, 150,000 replicated and 30,000 exploratory shots, excluding diagnostic smoke tests and the repeated pilot. Unclipped FP32 matched the ldpc reference correction vectors on 190,999/191,000 shots; the sole mismatch was a nonconverged case with no failure classification change.

## Reproduce (Python 3.11)

Use a clean virtual environment and the pinned requirements. Do not overwrite archive inputs or results.

Windows PowerShell:

    python -m venv .venv
    .\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
    .\.venv\Scripts\python.exe -m pytest -q
    $env:PYTHONPATH='src'
    .\.venv\Scripts\python.exe verify_results.py results/confirmatory
    .\.venv\Scripts\python.exe replay_saved.py results/confirmatory

Linux/macOS:

    python3 -m venv .venv
    .venv/bin/python -m pip install -r requirements-lock.txt
    .venv/bin/python -m pytest -q
    PYTHONPATH=src .venv/bin/python verify_results.py results/confirmatory
    PYTHONPATH=src .venv/bin/python replay_saved.py results/confirmatory

Repeat verify_results.py for each result folder containing summary.json; replay saved inputs for the desired setting. The saved samples.npz is canonical: resampling with Stim can produce different streams across platforms even with the same seed. Run python -m qec_bp.cli --confirmatory --output results/my_confirmation with PYTHONPATH=src for a new sample set. Do not treat a new run as exact replay unless its input hash matches.

## Repository map

- src/qec_bp/: model conversion, decoder, metrics and CLI.
- tests/: 11 tests covering parity, min-sum, quantization and failure accounting.
- configs/: fixed protocols and seeds.
- results/: archived circuit models, detector samples, corrections, summaries, raw per-shot CSVs and figures. pilot_validated and reproduction are repeats of the original pilot, not additional independent shots.
- verify_results.py: independent recomputation of metrics from saved data.
- replay_saved.py: reproduces correction vectors from canonical samples.
- [REPORT.md](REPORT.md), [robustness report](results/robustness/ROBUSTNESS_REPORT.md), [FINAL_REVIEW.md](FINAL_REVIEW.md): details, caveats and technical review.
- [ATTRIBUTION.md](ATTRIBUTION.md): actual contributions and status of personal verification.
- SHA256SUMS_public.json: integrity hashes of this public copy.

## Scope and limitations

Quantization stores one byte rather than four per message. This is a 4:1 stored message-array payload ratio, not a measurement of whole-process memory, throughput, or acceleration. Both modes clip to +/-20, quantization rounds ties to even at scale 6, and beliefs and accumulation use floating point. Decoder is plain normalized min-sum BP (factor .75, cap 32). All-shot failure includes nonconvergence, invalid corrections or wrong logical parity; conditional logical error is separate. No OSD or Relay post-processing was tested.

The public copy removes private working notes, transient logs, machine identifiers, image textual metadata and original archive-specific hashes. Code, sample matrices, correction arrays and per-shot measurements are byte-identical to the reviewed experiment. Sanitized protocol/environment metadata retains scientific parameters, package versions and input hashes. The new manifest checks the public files. The review was conducted with AI tools; the owner's personal hands-on verification remains unrecorded. See attribution.
