from __future__ import annotations

from pathlib import Path
from typing import Dict

import matplotlib.pyplot as plt
import numpy as np
from sklearn.calibration import calibration_curve

from .metrics import binary_metrics, curve_points


MODEL_LABELS = {
    "RetiAF_Score": "RetiAF",
    "Hybrid_RetiAF_Score": "Hybrid_RetiAF",
}


def plot_roc_pr_calibration(df, score_columns, label_column: str, output_dir: Path) -> Dict[str, Dict[str, float]]:
    output_dir.mkdir(parents=True, exist_ok=True)
    y_true = df[label_column].astype(int).to_numpy()
    metrics = {}

    fig_roc, ax_roc = plt.subplots(figsize=(5, 5))
    fig_pr, ax_pr = plt.subplots(figsize=(5, 5))
    fig_cal, ax_cal = plt.subplots(figsize=(5, 5))
    ax_roc.plot([0, 1], [0, 1], color="0.7", linestyle="--", linewidth=1)
    prevalence = float(np.mean(y_true))
    ax_pr.axhline(prevalence, color="0.7", linestyle="--", linewidth=1)
    ax_cal.plot([0, 1], [0, 1], color="0.7", linestyle="--", linewidth=1)

    for column in score_columns:
        y_score = df[column].astype(float).to_numpy()
        label = MODEL_LABELS.get(column, column)
        model_metrics = binary_metrics(y_true, y_score)
        metrics[label] = model_metrics
        fpr, tpr, precision, recall = curve_points(y_true, y_score)
        ax_roc.plot(fpr, tpr, linewidth=2, label=f"{label} AUROC={model_metrics['auroc']:.3f}")
        ax_pr.plot(recall, precision, linewidth=2, label=f"{label} AUPRC={model_metrics['auprc']:.3f}")
        prob_true, prob_pred = calibration_curve(y_true, y_score, n_bins=10, strategy="quantile")
        ax_cal.plot(prob_pred, prob_true, marker="o", linewidth=2, label=label)

    ax_roc.set_xlabel("False positive rate")
    ax_roc.set_ylabel("True positive rate")
    ax_roc.legend(frameon=False)
    ax_roc.set_title("ROC curve")
    ax_roc.set_aspect("equal", adjustable="box")

    ax_pr.set_xlabel("Recall")
    ax_pr.set_ylabel("Precision")
    ax_pr.legend(frameon=False)
    ax_pr.set_title("Precision-recall curve")

    ax_cal.set_xlabel("Predicted probability")
    ax_cal.set_ylabel("Observed probability")
    ax_cal.legend(frameon=False)
    ax_cal.set_title("Calibration")
    ax_cal.set_aspect("equal", adjustable="box")

    for fig, stem in [(fig_roc, "roc_curves"), (fig_pr, "precision_recall_curves"), (fig_cal, "calibration")]:
        fig.tight_layout()
        fig.savefig(output_dir / f"{stem}.png", dpi=300)
        fig.savefig(output_dir / f"{stem}.svg")
        plt.close(fig)

    return metrics

