from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import RetinaAFDataset, build_transform, collect_images, read_clinical_table
from src.metrics import binary_metrics
from src.modeling import create_model, load_trained_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run RetiAF and Hybrid_RetiAF inference.")
    parser.add_argument("--input-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--retiaf-checkpoint", type=Path, default=None)
    parser.add_argument("--hybrid-checkpoint", type=Path, default=None)
    parser.add_argument("--clinical-csv", type=Path, default=None)
    parser.add_argument("--chadsvas-source", choices=["auto", "column", "calculate"], default="auto")
    parser.add_argument("--female-code", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--threshold", type=float, default=0.5)
    return parser.parse_args()


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_maps(args: argparse.Namespace, image_names: List[str]):
    if args.clinical_csv is None:
        if args.hybrid_checkpoint is not None:
            raise ValueError("--clinical-csv is required when --hybrid-checkpoint is supplied.")
        return {}, {}
    return read_clinical_table(
        args.clinical_csv,
        image_names,
        chadsvas_source=args.chadsvas_source,
        female_code=args.female_code,
    )


@torch.no_grad()
def score_model(model, model_name: str, loader, device: torch.device) -> Dict[str, float]:
    model.eval()
    scores: Dict[str, float] = {}
    for images, _, features, paths in loader:
        images = images.to(device, non_blocking=True)
        features = features.to(device, non_blocking=True)
        with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
            logits = model(images, features) if model_name == "hybrid_retiaf" else model(images)
            probabilities = torch.softmax(logits, dim=1)[:, 1]
        for path, score in zip(paths, probabilities.detach().cpu().numpy().astype(float)):
            scores[Path(path).name] = float(score)
    return scores


def maybe_metrics(predictions: pd.DataFrame, score_column: str, threshold: float) -> Optional[Dict[str, float]]:
    labeled = predictions[predictions["gt_I48"].isin([0, 1])].copy()
    if len(labeled) != len(predictions) or labeled["gt_I48"].nunique() != 2:
        return None
    return binary_metrics(labeled["gt_I48"].astype(int), labeled[score_column].astype(float), threshold=threshold)


def main() -> None:
    args = parse_args()
    if args.retiaf_checkpoint is None and args.hybrid_checkpoint is None:
        raise ValueError("Supply at least one of --retiaf-checkpoint or --hybrid-checkpoint.")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    device = choose_device(args.device)
    image_paths = collect_images(args.input_dir)
    if not image_paths:
        raise FileNotFoundError(f"No images found under {args.input_dir}")
    feature_map, label_map = load_maps(args, [path.name for path in image_paths])
    dataset = RetinaAFDataset(
        image_root=args.input_dir,
        split="test",
        transform=build_transform("test", args.input_size),
        feature_map=feature_map,
        label_map=label_map,
        require_labels=False,
        require_features=args.hybrid_checkpoint is not None,
    )
    loader = DataLoader(dataset, batch_size=args.batch_size, shuffle=False, num_workers=0, pin_memory=torch.cuda.is_available())

    rows = []
    for path in dataset.image_paths:
        label = dataset._label_for(path)
        rows.append(
            {
                "Patient": path.name,
                "image_path": str(path.relative_to(args.input_dir)),
                "gt_I48": "" if label is None else int(label),
                "CHADSVAS": float(feature_map[path.name]) if path.name in feature_map else "",
            }
        )
    predictions = pd.DataFrame(rows)

    if args.retiaf_checkpoint is not None:
        model = create_model("retiaf", input_size=args.input_size).to(device)
        load_trained_checkpoint(model, args.retiaf_checkpoint, device)
        scores = score_model(model, "retiaf", loader, device)
        predictions["RetiAF_Score"] = predictions["Patient"].map(scores)
        predictions["RetiAF_Prediction"] = (predictions["RetiAF_Score"] >= args.threshold).astype(int)

    if args.hybrid_checkpoint is not None:
        model = create_model("hybrid_retiaf", input_size=args.input_size).to(device)
        load_trained_checkpoint(model, args.hybrid_checkpoint, device)
        scores = score_model(model, "hybrid_retiaf", loader, device)
        predictions["Hybrid_RetiAF_Score"] = predictions["Patient"].map(scores)
        predictions["Hybrid_RetiAF_Prediction"] = (predictions["Hybrid_RetiAF_Score"] >= args.threshold).astype(int)

    predictions.to_csv(args.output_dir / "individual_predictions.csv", index=False, quoting=csv.QUOTE_MINIMAL)

    summary = []
    for column, model_name in [("RetiAF_Score", "RetiAF"), ("Hybrid_RetiAF_Score", "Hybrid_RetiAF")]:
        if column not in predictions.columns:
            continue
        row = {
            "model": model_name,
            "n_samples": int(len(predictions)),
            "n_labeled": int(predictions["gt_I48"].isin([0, 1]).sum()),
            "score_mean": float(np.nanmean(predictions[column])),
            "score_std": float(np.nanstd(predictions[column])),
            "score_min": float(np.nanmin(predictions[column])),
            "score_max": float(np.nanmax(predictions[column])),
        }
        metrics = maybe_metrics(predictions, column, args.threshold)
        if metrics is not None:
            row.update(metrics)
        summary.append(row)
    pd.DataFrame(summary).to_csv(args.output_dir / "summary_metrics.csv", index=False)
    (args.output_dir / "summary_metrics.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
