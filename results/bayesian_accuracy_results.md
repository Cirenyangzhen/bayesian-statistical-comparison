# Bayesian Accuracy Comparison Summary

- **Timestamp**: 2026-08-23 18:39:00
- **Data file**: `FOLD_M_1.csv`
- **YOLO scores**: `yolo_mAP50_mean` (mean across three seeds)
- **RTMDet scores**: `rtmdet_mAP50`
- **Method**: Paired Bayesian Sign Test
- **Cross-validation folds**: 5
- **ROPE**: ±0.05 mAP@0.5

## Raw Input Metrics

| Fold | YOLOv8n-seg (3-seed mean) | RTMDet-Ins-tiny | Difference (RTMDet - YOLO) |
| --- | ---: | ---: | ---: |
| Fold 1 | 0.6015 | 0.6300 | +0.0285 |
| Fold 2 | 0.4578 | 0.5240 | +0.0662 |
| Fold 3 | 0.9207 | 0.9350 | +0.0143 |
| Fold 4 | 0.9735 | 0.9650 | -0.0085 |
| Fold 5 | 0.8867 | 0.9150 | +0.0283 |


## Descriptive Results

- **YOLOv8n-seg mean mAP@0.5**: 0.7680
- **RTMDet-Ins-tiny mean mAP@0.5**: 0.7938
- **Mean difference (RTMDet - YOLO)**: +0.0258
- **Folds inside ±0.05 ROPE**: 4/5

## Bayesian Posterior Probabilities

- **P(RTMDet > YOLO)**: 3.07%
- **P(Practically Equivalent)**: 96.93%
- **P(YOLO > RTMDet)**: 0.00%

## Conclusion

Strong evidence of practical equivalence within the ±0.05 mAP@0.5 ROPE.
