"""K-fold cross-validation of EfficientNet-B0 on the train + validation images.

The test split is never used. Identical photos (ACNE04 contains some) always stay in the same
fold. Each fold is scored after its last epoch: picking the best epoch on the fold that is being
scored would give optimistic results.
"""

import argparse
import hashlib
import json
from pathlib import Path

import mlflow
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
import torch
from torch import nn
from torch.optim import AdamW
from torch.optim.lr_scheduler import CosineAnnealingLR
from torch.utils.data import DataLoader

from src.data.dataset import ACNE04Dataset, stratified_split_samples
from src.data.transforms import get_train_transforms, get_val_test_transforms
from src.models.architecture import build_efficientnet_b0
from src.models.train import evaluate_one_epoch, set_seed, train_one_epoch


def make_folds(samples: list, n_folds: int, seed: int) -> list:
    """Return stratified (train_index, validation_index) pairs, with duplicates kept together."""
    labels = [label for _, label in samples]
    groups = [hashlib.md5(Path(path).read_bytes()).hexdigest() for path, _ in samples]
    splitter = StratifiedGroupKFold(n_splits=n_folds, shuffle=True, random_state=seed)
    return list(splitter.split(np.zeros(len(samples)), labels, groups))


def run_fold(train: list, val: list, args: argparse.Namespace, device: torch.device) -> dict:
    set_seed(args.seed)
    loaders = [
        DataLoader(
            ACNE04Dataset(args.data_dir, samples=items, transform=transform),
            batch_size=args.batch_size, shuffle=shuffle, num_workers=args.num_workers,
        )
        for items, transform, shuffle in (
            (train, get_train_transforms(), True), (val, get_val_test_transforms(), False)
        )
    ]
    model = build_efficientnet_b0(pretrained=not args.no_pretrained).to(device)
    counts = np.bincount([label for _, label in train], minlength=4)
    weights = torch.tensor(len(train) / (4 * np.maximum(counts, 1)), dtype=torch.float32, device=device)
    criterion = nn.CrossEntropyLoss(weight=weights)
    optimizer = AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = CosineAnnealingLR(optimizer, T_max=args.epochs, eta_min=1e-6)
    for _ in range(args.epochs):
        train_one_epoch(
            model=model, dataloader=loaders[0], criterion=criterion, optimizer=optimizer,
            device=device, num_classes=4,
        )
        scheduler.step()
    _, accuracy, macro_f1 = evaluate_one_epoch(
        model=model, dataloader=loaders[1], criterion=criterion, device=device, num_classes=4
    )
    return {"accuracy": float(accuracy), "macro_f1": float(macro_f1)}


def cross_validate(args: argparse.Namespace) -> dict:
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val, _ = stratified_split_samples(ACNE04Dataset(args.data_dir).samples, seed=args.seed)
    samples = train + val

    mlflow.set_tracking_uri(args.tracking_uri)
    mlflow.set_experiment("SkinWise-ACNE04-EfficientNetB0")
    scores = []
    with mlflow.start_run(run_name=f"CrossValidation-{args.folds}fold"):
        mlflow.log_params({
            "folds": args.folds, "epochs": args.epochs, "learning_rate": args.lr,
            "batch_size": args.batch_size, "weight_decay": args.weight_decay, "seed": args.seed,
            "pretrained": not args.no_pretrained, "n_samples": len(samples),
        })
        for number, (train_idx, val_idx) in enumerate(make_folds(samples, args.folds, args.seed), start=1):
            score = run_fold([samples[i] for i in train_idx], [samples[i] for i in val_idx], args, device)
            scores.append(score)
            mlflow.log_metrics({f"cv_fold_{k}": v for k, v in score.items()}, step=number)
            print(f"Fold {number}/{args.folds}: {score}", flush=True)
        summary = {"folds": args.folds, "epochs": args.epochs, "n_samples": len(samples)}
        for key in ("accuracy", "macro_f1"):
            values = [s[key] for s in scores]
            summary[f"{key}_mean"] = round(float(np.mean(values)), 4)
            summary[f"{key}_std"] = round(float(np.std(values, ddof=1)), 4)
            mlflow.log_metrics({f"cv_{key}_mean": summary[f"{key}_mean"], f"cv_{key}_std": summary[f"{key}_std"]})
        summary["per_fold"] = scores
    args.output.write_text(json.dumps(summary, indent=2), encoding="utf-8")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=Path("data/raw/acne_1024"))
    parser.add_argument("--folds", type=int, default=5)
    parser.add_argument("--epochs", type=int, default=15)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-2)
    parser.add_argument("--num-workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-pretrained", action="store_true", help="Random weights (offline smoke test).")
    parser.add_argument("--tracking-uri", default="sqlite:///mlruns.db")
    parser.add_argument("--output", type=Path, default=Path("metrics/cv.json"))
    print(json.dumps(cross_validate(parser.parse_args()), indent=2))
