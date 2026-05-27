from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from src.plotting import plot_roc_pr_calibration


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Draw publication-style evaluation figures from prediction CSVs.")
    parser.add_argument("--predictions", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--label-column", default="gt_I48")
    parser.add_argument("--score-columns", nargs="+", default=["RetiAF_Score", "Hybrid_RetiAF_Score"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    df = pd.read_csv(args.predictions)
    missing = [column for column in [args.label_column, *args.score_columns] if column not in df.columns]
    if missing:
        raise ValueError(f"Missing required columns in {args.predictions}: {missing}")
    df = df.dropna(subset=[args.label_column, *args.score_columns]).copy()
    df = df[df[args.label_column].isin([0, 1])]
    if df[args.label_column].nunique() != 2:
        raise ValueError("The label column must contain both classes 0 and 1 for figure drawing.")
    metrics = plot_roc_pr_calibration(df, args.score_columns, args.label_column, args.output_dir)
    pd.DataFrame.from_dict(metrics, orient="index").rename_axis("model").reset_index().to_csv(
        args.output_dir / "figure_metrics.csv", index=False
    )
    (args.output_dir / "figure_metrics.json").write_text(json.dumps(metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
