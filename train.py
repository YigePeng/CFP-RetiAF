from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from src.data import RetinaAFDataset, build_transform, collect_images, read_clinical_table
from src.metrics import binary_metrics
from src.modeling import create_model, load_pretrained_backbone, load_trained_checkpoint


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Fine-tune RetiAF or Hybrid_RetiAF.")
    parser.add_argument("--data-dir", type=Path, required=True, help="Folder containing train/val/test image folders.")
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--model", choices=["retiaf", "hybrid_retiaf"], default="retiaf")
    parser.add_argument("--clinical-csv", type=Path, default=None, help="CSV with image_name/Patient and CHADSVAS.")
    parser.add_argument("--chadsvas-source", choices=["auto", "column", "calculate"], default="auto")
    parser.add_argument("--female-code", choices=["auto", "0", "1"], default="auto")
    parser.add_argument("--pretrained", type=Path, default=None, help="RETFound CFP pretrained checkpoint.")
    parser.add_argument("--resume", type=Path, default=None, help="Resume/evaluate a trained checkpoint.")
    parser.add_argument("--eval-only", action="store_true")
    parser.add_argument("--epochs", type=int, default=100)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=6.25e-5, help="Learning rate after warm-up.")
    parser.add_argument("--warmup-epochs", type=int, default=10, help="Epochs of linear learning rate warm-up.")
    parser.add_argument("--weight-decay", type=float, default=0.01)
    parser.add_argument("--input-size", type=int, default=224)
    parser.add_argument("--drop-path", type=float, default=0.1)
    parser.add_argument("--num-workers", type=int, default=4)
    parser.add_argument("--device", choices=["auto", "cpu", "cuda"], default="auto")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    if args.warmup_epochs < 0:
        parser.error("--warmup-epochs must be nonnegative")
    return args


def choose_device(requested: str) -> torch.device:
    if requested == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("--device cuda was requested, but CUDA is not available.")
        return torch.device("cuda")
    if requested == "auto" and torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("cpu")


def load_features_and_labels(args: argparse.Namespace) -> Tuple[Dict[str, float], Dict[str, int]]:
    image_names = [path.name for path in collect_images(args.data_dir)]
    if args.clinical_csv is None:
        if args.model == "hybrid_retiaf":
            raise ValueError("--clinical-csv is required for Hybrid_RetiAF training/evaluation.")
        return {}, {}
    return read_clinical_table(
        args.clinical_csv,
        image_names,
        chadsvas_source=args.chadsvas_source,
        female_code=args.female_code,
    )


def make_loader(args: argparse.Namespace, split: str, feature_map, label_map, shuffle: bool) -> DataLoader:
    dataset = RetinaAFDataset(
        image_root=args.data_dir,
        split=split,
        transform=build_transform(split, args.input_size),
        feature_map=feature_map,
        label_map=label_map,
        require_labels=True,
        require_features=args.model == "hybrid_retiaf",
    )
    return DataLoader(
        dataset,
        batch_size=args.batch_size,
        shuffle=shuffle,
        num_workers=args.num_workers,
        pin_memory=torch.cuda.is_available(),
        drop_last=split == "train",
    )


def forward_model(model, model_name: str, images, features):
    if model_name == "hybrid_retiaf":
        return model(images, features)
    return model(images)


def run_epoch(model, loader, optimizer, scaler, criterion, device, args, train: bool, epoch: int = 0):
    model.train(train)
    losses: List[float] = []
    all_labels: List[int] = []
    all_scores: List[float] = []
    all_patients: List[str] = []
    all_paths: List[str] = []

    warmup_steps = args.warmup_epochs * len(loader)
    for step, (images, labels, features, paths) in enumerate(loader, start=epoch * len(loader)):
        images = images.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)
        features = features.to(device, non_blocking=True)

        with torch.set_grad_enabled(train):
            with torch.cuda.amp.autocast(enabled=device.type == "cuda"):
                logits = forward_model(model, args.model, images, features)
                loss = criterion(logits, labels)
            if train:
                if warmup_steps and step <= warmup_steps:
                    for group in optimizer.param_groups:
                        group["lr"] = args.lr * min(step / max(warmup_steps - 1, 1), 1.0)
                optimizer.zero_grad(set_to_none=True)
                scaler.scale(loss).backward()
                scaler.step(optimizer)
                scaler.update()

        probabilities = torch.softmax(logits.detach(), dim=1)[:, 1]
        losses.append(float(loss.detach().cpu().item()))
        all_labels.extend(labels.detach().cpu().numpy().astype(int).tolist())
        all_scores.extend(probabilities.cpu().numpy().astype(float).tolist())
        all_patients.extend([Path(path).name for path in paths])
        all_paths.extend(paths)

    metrics = binary_metrics(all_labels, all_scores, threshold=args.threshold)
    metrics["loss"] = float(np.mean(losses)) if losses else np.nan
    predictions = pd.DataFrame(
        {
            "Patient": all_patients,
            "image_path": all_paths,
            "gt_I48": all_labels,
            "score": all_scores,
        }
    )
    return metrics, predictions


def save_predictions(predictions: pd.DataFrame, model_name: str, path: Path) -> None:
    score_column = "RetiAF_Score" if model_name == "retiaf" else "Hybrid_RetiAF_Score"
    output = predictions.rename(columns={"score": score_column})
    output.to_csv(path, index=False, quoting=csv.QUOTE_MINIMAL)


def main() -> None:
    args = parse_args()
    args.output_dir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    device = choose_device(args.device)
    feature_map, label_map = load_features_and_labels(args)
    train_loader = make_loader(args, "train", feature_map, label_map, shuffle=True)
    val_loader = make_loader(args, "val", feature_map, label_map, shuffle=False)
    test_loader = make_loader(args, "test", feature_map, label_map, shuffle=False)

    model = create_model(args.model, input_size=args.input_size, num_classes=2, drop_path=args.drop_path).to(device)
    if args.pretrained is not None and not args.eval_only:
        load_pretrained_backbone(model, args.pretrained)
        model.to(device)
    if args.resume is not None:
        load_trained_checkpoint(model, args.resume, device)

    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    criterion = torch.nn.CrossEntropyLoss()
    scaler = torch.cuda.amp.GradScaler(enabled=device.type == "cuda")
    history = []
    best_val_loss = np.inf
    best_path = args.output_dir / "checkpoint-best.pth"

    if args.eval_only:
        test_metrics, test_predictions = run_epoch(model, test_loader, optimizer, scaler, criterion, device, args, train=False)
        save_predictions(test_predictions, args.model, args.output_dir / "test_predictions.csv")
        (args.output_dir / "metrics_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")
        return

    for epoch in range(args.epochs):
        train_metrics, _ = run_epoch(model, train_loader, optimizer, scaler, criterion, device, args, train=True, epoch=epoch)
        val_metrics, val_predictions = run_epoch(model, val_loader, optimizer, scaler, criterion, device, args, train=False)
        row = {"epoch": epoch, **{f"train_{k}": v for k, v in train_metrics.items()}, **{f"val_{k}": v for k, v in val_metrics.items()}}
        history.append(row)
        pd.DataFrame(history).to_csv(args.output_dir / "training_log.csv", index=False)
        save_predictions(val_predictions, args.model, args.output_dir / "val_predictions_latest.csv")

        # if val_metrics["auroc"] > best_val_auroc:
        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            torch.save({"model": model.state_dict(), "args": vars(args), "epoch": epoch, "val_metrics": val_metrics}, best_path)

    load_trained_checkpoint(model, best_path, device)
    test_metrics, test_predictions = run_epoch(model, test_loader, optimizer, scaler, criterion, device, args, train=False)
    save_predictions(test_predictions, args.model, args.output_dir / "test_predictions.csv")
    (args.output_dir / "metrics_test.json").write_text(json.dumps(test_metrics, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
