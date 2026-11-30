# Input Data and Provenance

This code example reads derived fold metrics and latency arrays. The four derived latency arrays are included. The original accuracy input is unavailable. The original images, annotation files, model checkpoints and deployment assets are outside the repository scope.

| Analysis | Expected input | Source and status |
| --- | --- | --- |
| Accuracy | `FOLD_M_1.csv` | Named in the original accuracy script and report. The source CSV has not been located. Requires five aligned rows and numeric columns `yolo_mAP50_mean` and `rtmdet_mAP50` on the 0–1 scale. The report preserves rounded fold metrics only. |
| Workstation ONNX | `YOLOv8n-seg (ONNX)_raw_latencies.npy` | Original project, `benchmark/` at `019167d32e`. 500 observations, 88.25 ms mean and 10.16 ms sample SD. |
| Workstation ONNX | `RTMDet-Ins-tiny (ONNX Full Model)_raw_latencies.npy` | Original project, `benchmark/` at `8522b188b6`. 500 observations, 139.20 ms mean and 11.27 ms sample SD. |
| Raspberry Pi sustained | `yolo_sustained_200.npy`, `rtmdet_sustained_200.npy` | Original project, `benchmark/`. Sustained-run arrays recorded in commit `3bced70`. 200 observations per model. |

Place each latency file in `data/latency/` or use `--data-dir`. Latency arrays must be one dimensional, numeric, finite and positive, and expressed in milliseconds. The similarly named arrays in the current MSc working tree are from a different run. Check the source revisions and descriptive statistics before using them.

## Analysis provenance

- `analysis/bayesian_accuracy.py` derives from `benchmark/bayesian_analysis_accuracy.py` at its last modifying commit `0a94e4f`.
- `analysis/bayesian_latency_onnx.py` derives from `benchmark/bayesian_analysis.py` at its last modifying commit `ef88a42`.
- `analysis/bayesian_latency_pi.py` derives from `benchmark/bayesian_analysis_pi.py` at its last modifying commit `df5a4c5`.

The adaptation adds explicit paths, input validation, noninteractive plots and separate output paths. Workstation files are selected by exact report filenames, and both sample counts are reported. Accuracy sampling now sets the original baycomp defaults explicitly and fixes a seed. Both latency scripts use the original Normal approximation, sample variances, ROPE and Monte Carlo size, with the original seed reset on each call.
