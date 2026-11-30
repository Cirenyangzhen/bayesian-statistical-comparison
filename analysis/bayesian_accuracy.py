#!/usr/bin/env python3
# -*- coding: utf-8 -*-

"""
Bayesian Accuracy Comparison
"""

import argparse
import sys
import time
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt

try:
    import baycomp
except ImportError:
    sys.stderr.write(
        "Error: 'baycomp' package is missing.\n"
        "Install it with:\n"
        "    pip install baycomp\n"
    )
    sys.exit(1)


style_name = (
    "seaborn-v0_8-whitegrid"
    if "seaborn-v0_8-whitegrid" in plt.style.available
    else "default"
)
plt.style.use(style_name)

plt.rcParams["font.sans-serif"] = [
    "Arial",
    "Helvetica",
    "DejaVu Sans",
]
plt.rcParams["axes.unicode_minus"] = False
plt.rcParams["axes.edgecolor"] = "#bdc3c7"
plt.rcParams["axes.linewidth"] = 0.8


def load_scores_from_combined(csv_path: Path):
    """
    Read the combined five-fold CSV and extract:

    - YOLOv8n-seg: 3-seed mean mAP@0.5
    - RTMDet-Ins-tiny: mAP@0.5

    Required columns:
        yolo_mAP50_mean
        rtmdet_mAP50
    """

    if not csv_path.exists():
        raise FileNotFoundError(
            f"Required file not found: {csv_path}"
        )

    df = pd.read_csv(csv_path)

    required_cols = [
        "yolo_mAP50_mean",
        "rtmdet_mAP50",
    ]

    missing = [
        c for c in required_cols
        if c not in df.columns
    ]

    if missing:
        raise KeyError(
            f"Missing columns: {missing}\n"
            f"Available columns: {df.columns.tolist()}"
        )

    yolo = np.asarray(
        df["yolo_mAP50_mean"].values,
        dtype=float,
    )

    rtmdet = np.asarray(
        df["rtmdet_mAP50"].values,
        dtype=float,
    )

    if len(yolo) != len(rtmdet):
        raise ValueError(
            f"Length mismatch: "
            f"YOLO={len(yolo)}, "
            f"RTMDet={len(rtmdet)}"
        )

    if len(yolo) != 5:
        raise ValueError("Expected exactly five paired fold results.")

    if not np.isfinite(yolo).all() or not np.isfinite(rtmdet).all():
        raise ValueError(
            "Non-finite values were found in the accuracy columns."
        )

    if ((yolo < 0) | (yolo > 1) | (rtmdet < 0) | (rtmdet > 1)).any():
        raise ValueError("Expected mAP@0.5 values on the [0, 1] scale.")

    return yolo, rtmdet


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parents[1] / "data",
                        help="Directory containing the original experiment input files")
    parser.add_argument("--output-dir", type=Path, default=Path("generated"),
                        help="Directory for generated reports and figures")
    args = parser.parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)


    data_path = args.data_dir / "FOLD_M_1.csv"

    try:
        yolo_scores, rtmdet_scores = (
            load_scores_from_combined(data_path)
        )
    except (
        FileNotFoundError,
        KeyError,
        ValueError,
    ) as exc:
        sys.stderr.write(f"ERROR: {exc}\n")
        return 1


    # Results are ordered as first model, ROPE, second model.

    rope = 0.05

    (
        p_rtmdet_better,
        p_equal,
        p_yolo_better,
    ) = baycomp.SignTest.probs(
        rtmdet_scores,
        yolo_scores,
        rope=rope,
        prior=1,
        nsamples=50_000,
        random_state=42,
    )


    diffs = rtmdet_scores - yolo_scores

    mean_yolo = np.mean(yolo_scores)
    mean_rtmdet = np.mean(rtmdet_scores)
    mean_difference = np.mean(diffs)

    inside_rope = np.sum(
        np.abs(diffs) <= rope
    )


    print("=" * 72)
    print(
        "Bayesian Accuracy Comparison: "
        "YOLOv8n-seg (3-seed mean) "
        "vs RTMDet-Ins-tiny"
    )
    print(
        f"Timestamp: "
        f"{time.strftime('%Y-%m-%d %H:%M:%S')}"
    )
    print(f"Data source: {data_path.name}")
    print("=" * 72)

    print(
        "YOLOv8n-seg (3-seed mean) mAP@0.5:"
    )
    print(
        [round(v, 4) for v in yolo_scores]
    )

    print(
        "RTMDet-Ins-tiny mAP@0.5:"
    )
    print(
        [round(v, 4) for v in rtmdet_scores]
    )

    print("-" * 72)

    print(
        f"Mean YOLO:   {mean_yolo:.4f}"
    )
    print(
        f"Mean RTMDet: {mean_rtmdet:.4f}"
    )
    print(
        f"Mean difference "
        f"(RTMDet - YOLO): "
        f"{mean_difference:+.4f}"
    )

    print(
        f"Folds inside ±{rope:.2f} ROPE: "
        f"{inside_rope}/{len(diffs)}"
    )

    print("-" * 72)

    print(
        f"Bayesian Sign Test "
        f"(ROPE = ±{rope:.2f})"
    )

    print(
        "P(RTMDet > YOLO):       "
        f"{p_rtmdet_better * 100:.4f}%"
    )

    print(
        "P(Practically Equal):    "
        f"{p_equal * 100:.4f}%"
    )

    print(
        "P(YOLO > RTMDet):        "
        f"{p_yolo_better * 100:.4f}%"
    )

    print("=" * 72)

    # Interpretation

    if p_equal > 0.95:
        conclusion = (
            "Strong evidence of practical equivalence "
            "within the ±0.05 mAP@0.5 ROPE."
        )

    elif p_rtmdet_better > 0.95:
        conclusion = (
            "Strong evidence that RTMDet-Ins-tiny "
            "has a practically meaningful accuracy advantage."
        )

    elif p_yolo_better > 0.95:
        conclusion = (
            "Strong evidence that YOLOv8n-seg "
            "has a practically meaningful accuracy advantage."
        )

    elif p_equal > 0.80:
        conclusion = (
            "Moderate evidence of practical equivalence "
            "within the ±0.05 mAP@0.5 ROPE."
        )

    elif p_equal > 0.50:
        conclusion = (
            "Weak evidence of practical equivalence "
            "within the ±0.05 mAP@0.5 ROPE."
        )

    else:
        conclusion = (
            "The posterior probabilities do not strongly "
            "support practical equivalence or a clear "
            "accuracy advantage for either model."
        )

    print(f"Conclusion: {conclusion}")


    md_path = args.output_dir / "bayesian_accuracy_results.md"

    md_text = f"""# Bayesian Accuracy Comparison Summary

- **Timestamp**: {time.strftime('%Y-%m-%d %H:%M:%S')}
- **Data file**: `{data_path.name}`
- **YOLO scores**: `yolo_mAP50_mean` (mean across three seeds)
- **RTMDet scores**: `rtmdet_mAP50`
- **Method**: Paired Bayesian Sign Test
- **Cross-validation folds**: {len(yolo_scores)}
- **ROPE**: ±{rope:.2f} mAP@0.5

## Raw Input Metrics

| Fold | YOLOv8n-seg (3-seed mean) | RTMDet-Ins-tiny | Difference (RTMDet - YOLO) |
| --- | ---: | ---: | ---: |
"""

    for i in range(len(yolo_scores)):
        md_text += (
            f"| Fold {i + 1} "
            f"| {yolo_scores[i]:.4f} "
            f"| {rtmdet_scores[i]:.4f} "
            f"| {diffs[i]:+.4f} |\n"
        )

    md_text += f"""

## Descriptive Results

- **YOLOv8n-seg mean mAP@0.5**: {mean_yolo:.4f}
- **RTMDet-Ins-tiny mean mAP@0.5**: {mean_rtmdet:.4f}
- **Mean difference (RTMDet - YOLO)**: {mean_difference:+.4f}
- **Folds inside ±{rope:.2f} ROPE**: {inside_rope}/{len(diffs)}

## Bayesian Posterior Probabilities

- **P(RTMDet > YOLO)**: {p_rtmdet_better * 100:.2f}%
- **P(Practically Equivalent)**: {p_equal * 100:.2f}%
- **P(YOLO > RTMDet)**: {p_yolo_better * 100:.2f}%

## Conclusion

{conclusion}
"""

    md_path.write_text(
        md_text,
        encoding="utf-8",
    )

    print(
        f"Markdown report saved to: "
        f"{md_path}"
    )


    fig, ax = plt.subplots(
        1,
        2,
        figsize=(11, 4.8),
        dpi=300,
    )

    folds = [
        f"Fold {i + 1}"
        for i in range(len(yolo_scores))
    ]

    x = np.arange(len(folds))
    width = 0.35


    # fold-level accuracy

    color_yolo = "#34495e"
    color_rtmdet = "#3498db"

    ax[0].bar(
        x - width / 2,
        yolo_scores,
        width,
        label="YOLOv8n-seg (3-seed mean)",
        color=color_yolo,
        edgecolor="#2c3e50",
        linewidth=0.8,
        alpha=0.90,
        zorder=2,
    )

    ax[0].bar(
        x + width / 2,
        rtmdet_scores,
        width,
        label="RTMDet-Ins-tiny",
        color=color_rtmdet,
        edgecolor="#2c3e50",
        linewidth=0.8,
        alpha=0.85,
        zorder=2,
    )

    ax[0].set_xlabel(
        "Cross-Validation Split",
        fontsize=10,
        fontweight="bold",
        labelpad=8,
    )

    ax[0].set_ylabel(
        "mAP@0.5 Score",
        fontsize=10,
        fontweight="bold",
        labelpad=8,
    )

    ax[0].set_title(
        "Paired 5-Fold mAP@0.5 Comparison",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    ax[0].set_xticks(x)
    ax[0].set_xticklabels(
        folds,
        fontsize=9,
    )

    ax[0].set_ylim(
        0,
        max(
            1.05,
            np.max(
                np.concatenate(
                    [
                        yolo_scores,
                        rtmdet_scores,
                    ]
                )
            )
            + 0.08,
        ),
    )

    ax[0].legend(
        loc="upper left",
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#dcdde1",
        fontsize=8.5,
    )

    ax[0].grid(
        True,
        axis="y",
        linestyle=":",
        alpha=0.5,
        zorder=1,
    )


    # Bayesian Sign Test posterior probabilities

    probability_labels = [
        "RTMDet > YOLO",
        "Equivalent",
        "YOLO > RTMDet",
    ]

    probabilities = np.array(
        [
            p_rtmdet_better,
            p_equal,
            p_yolo_better,
        ]
    ) * 100

    probability_colors = [
        "#3498db",
        "#95a5a6",
        "#34495e",
    ]

    bars = ax[1].bar(
        probability_labels,
        probabilities,
        color=probability_colors,
        edgecolor="#2c3e50",
        linewidth=0.8,
        alpha=0.85,
        zorder=2,
    )

    ax[1].set_ylabel(
        "Posterior Probability (%)",
        fontsize=10,
        fontweight="bold",
        labelpad=8,
    )

    ax[1].set_title(
        "Bayesian Sign Test Posterior Probabilities",
        fontsize=11,
        fontweight="bold",
        pad=10,
    )

    ax[1].set_ylim(
        0,
        105,
    )

    ax[1].grid(
        True,
        axis="y",
        linestyle=":",
        alpha=0.5,
        zorder=1,
    )

    ax[1].tick_params(
        axis="x",
        labelsize=8.5,
    )

    for bar, value in zip(
        bars,
        probabilities,
    ):
        ax[1].text(
            bar.get_x()
            + bar.get_width() / 2,
            min(value + 2, 101),
            f"{value:.2f}%",
            ha="center",
            va="bottom",
            fontsize=9,
            fontweight="bold",
        )

    # ROPE annotation
    ax[1].text(
        0.82,
        0.94,
        f"ROPE = ±{rope:.2f} mAP@0.5",
        transform=ax[1].transAxes,
        horizontalalignment="center",
        verticalalignment="top",
        fontsize=9,
        bbox=dict(
            boxstyle="round,pad=0.4",
            facecolor="#ffffff",
            alpha=0.92,
            edgecolor="#dcdde1",
        ),
    )


    plt.tight_layout()

    png_out = args.output_dir / "bayesian_analysis_accuracy.png"

    pdf_out = args.output_dir / "bayesian_analysis_accuracy.pdf"

    plt.savefig(
        png_out,
        dpi=300,
        bbox_inches="tight",
    )

    plt.savefig(
        pdf_out,
        bbox_inches="tight",
    )

    plt.close()

    print(
        f"Figures successfully saved:\n"
        f"  {png_out}\n"
        f"  {pdf_out}"
    )

    return 0


if __name__ == "__main__":
    sys.exit(main())