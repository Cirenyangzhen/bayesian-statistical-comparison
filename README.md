# Bayesian Statistical Comparison

## Overview

This code example is adapted from MSc Data Science research at the University of Bristol on statistical evaluation of lightweight instance segmentation models under accuracy and latency constraints. It compares YOLOv8n-seg and RTMDet-Ins-tiny using paired fold metrics and two independent-sample latency analyses.

## Research Questions

1. Do the two models exhibit practically meaningful differences in segmentation accuracy?
2. How large are their inference latency differences under comparable experimental conditions?
3. How can posterior probabilities and practical equivalence thresholds support interpretable model comparison?

## Statistical Methodology

- **Accuracy.** A paired Bayesian sign test takes one mAP@0.5 score per model per fold. The region of practical equivalence (ROPE) is ±0.05 on the 0–1 scale. With RTMDet as the first argument, the probabilities refer to RTMDet superiority, practical equivalence, and YOLO superiority, in that order. The sign test uses 50,000 Dirichlet draws with prior weight 1 in the ROPE. The probabilities are the fractions of draws in which each region has the largest mass.
- **Latency.** Each script uses a plug-in normal approximation for the mean difference, RTMDet minus YOLO. Its variance is the sum of the two sample-variance-over-sample-size terms. The scripts draw 10,000 independent Monte Carlo samples, estimate mass below, within, and above the ±10 ms ROPE, and report the 2.5th and 97.5th percentiles. Positive differences favour YOLO for latency.

## Experimental Design

Accuracy was evaluated on five scene-grouped validation folds. Each fold pairs RTMDet's score with the mean YOLO score over three random seeds. The three-seed mean contributes one observation per fold. The workstation ONNX comparison uses 500 latency observations per model. The Raspberry Pi 5 sustained comparison uses 200 observations per model from the same benchmark harness with four inference threads, as recorded in the source project's benchmark history.

## Results

| Analysis | YOLO | RTMDet | RTMDet minus YOLO | Practical equivalence | Evidence |
| --- | ---: | ---: | ---: | ---: | --- |
| Paired accuracy | 0.7680 | 0.7938 | +0.0258 mAP@0.5 | 96.93% historical | The rounded report table yields the listed descriptive values, 4/5 within ROPE, and 96.85% equivalence at seed 42. Original CSV unavailable. |
| Workstation ONNX | 88.25 ms | 139.20 ms | +50.95 ms, 95% interval [49.61, 52.29] ms | 0.00% | Reproduced with archived inputs. |
| Raspberry Pi 5 sustained ONNX | 230.17 ms | 380.26 ms | +150.09 ms, 95% interval [145.30, 154.87] ms | 0.00% | Reproduced with original arrays. |

The historical accuracy report did not record a Monte Carlo seed. One rerun of the unmodified script on the rounded values gave 96.936%. In a sensitivity check on the same rounded table at seed 42, a prior weight of 0.5 gave 95.61%, and weight 2 gave 98.39%. The 0.08 percentage-point difference between its equivalence estimate and the seeded cross-check is consistent with ordinary Monte Carlo variation. The rounded table is secondary evidence; the original CSV is needed for exact input replication.

In both latency reruns, all 10,000 Monte Carlo draws placed RTMDet more than 10 ms above YOLO. The percentages are finite-simulation estimates under the stated approximation.

![Paired fold accuracy and Bayesian sign-test probabilities](figures/bayesian_analysis_accuracy.png)

**Figure 1.** Paired mAP@0.5 across five folds and the historical probabilities for practical superiority and equivalence.

![Workstation ONNX latency and posterior difference](figures/bayesian_analysis_onnx.png)

**Figure 2.** Workstation ONNX latency distributions and the approximate distribution of RTMDet minus YOLO mean latency.

![Raspberry Pi sustained latency and posterior difference](figures/bayesian_analysis_pi_final.png)

**Figure 3.** Raspberry Pi 5 sustained latency distributions and the approximate mean difference relative to the ±10 ms ROPE.

## Reproducibility

Use Python 3.12.6. In an isolated environment, install the [pinned dependencies](requirements.txt). Consult the [input manifest](data/README.md) for exact filenames and provenance. The four latency arrays are included. The original accuracy CSV is unavailable, so that command requires a separately obtained original input.

```bash
python -m pip install -r requirements.txt
python analysis/bayesian_accuracy.py
python analysis/bayesian_latency_onnx.py
python analysis/bayesian_latency_pi.py
```

Each command accepts `--data-dir` and `--output-dir`. The default input directories are `data/` for accuracy and `data/latency/` for latency. Reports and figures go to `generated/` by default.

| Analysis | Report | Figure names (PNG and PDF) |
| --- | --- | --- |
| Accuracy | `bayesian_accuracy_results.md` | `bayesian_analysis_accuracy` |
| Workstation ONNX | `bayesian_latency_results_unpaired.txt` | `bayesian_analysis_onnx` |
| Raspberry Pi sustained | `bayesian_latency_pi_results.txt` | `bayesian_analysis_pi_final` |

The accuracy script fixes the formerly implicit sampling seed to 42. Small differences from any historical unseeded posterior estimate are possible. The latency scripts retain the original seed of 42. No model fitting or hardware rerun is required to repeat these statistical calculations from the input files.

## Limitations

Five folds provide limited information, and overlapping training sets can induce dependence. The sign test does not adjust for this dependency. The three-seed mean does not propagate within-fold variation. Equivalence depends on the selected ROPE and the sign-test prior. The normal approximation uses estimated sample variances and assumes independence within and between samples. Temporal dependence, thermal drift, or other run effects in sustained inference may narrow the nominal interval relative to the actual uncertainty. The reported intervals are conditional on this approximation.

## References

- Benavoli, A., Corani, G., Demšar, J., & Zaffalon, M. (2017). *Time for a Change: a Tutorial for Comparing Multiple Classifiers Through Bayesian Analysis*. Journal of Machine Learning Research, 18(77), 1–36. [Publisher record](https://www.jmlr.org/papers/v18/16-305.html).
- Demšar, J., & contributors. *baycomp*, version 1.0.3. [Source repository](https://github.com/janezd/baycomp) and [package release](https://pypi.org/project/baycomp/1.0.3/).
