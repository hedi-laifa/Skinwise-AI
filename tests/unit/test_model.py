"""Model architecture, training step, metrics and cross-validation folds."""

from pathlib import Path

import pytest
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset

from src.models.architecture import build_efficientnet_b0
from src.models.cross_validate import make_folds
from src.models.evaluate import compute_metrics
from src.models.train import train_one_epoch


def test_model_outputs_one_logit_per_class() -> None:
    model = build_efficientnet_b0(pretrained=False).eval()
    with torch.no_grad():
        assert tuple(model(torch.zeros(2, 3, 224, 224)).shape) == (2, 4)


def test_freeze_backbone_only_trains_the_classifier() -> None:
    model = build_efficientnet_b0(pretrained=False, freeze_backbone=True)
    trainable = [name for name, p in model.named_parameters() if p.requires_grad]
    assert trainable and all(name.startswith("classifier") for name in trainable)


def test_too_few_classes_is_rejected() -> None:
    with pytest.raises(ValueError):
        build_efficientnet_b0(num_classes=1, pretrained=False)


def test_training_reduces_the_loss() -> None:
    torch.manual_seed(0)
    labels = torch.arange(32) % 4
    images = torch.randn(32, 3, 8, 8) * 0.1 + labels.view(-1, 1, 1, 1)
    loader = DataLoader(TensorDataset(images, labels), batch_size=8)
    model = nn.Sequential(nn.Flatten(), nn.Linear(192, 4))
    optimizer = torch.optim.AdamW(model.parameters(), lr=1e-2)
    losses = [
        train_one_epoch(
            model=model, dataloader=loader, criterion=nn.CrossEntropyLoss(), optimizer=optimizer,
            device=torch.device("cpu"), num_classes=4,
        )[0]
        for _ in range(10)
    ]
    assert losses[-1] < losses[0]


def test_metrics_on_a_known_example() -> None:
    metrics = compute_metrics([0, 0, 1, 2, 3], [0, 1, 1, 2, 2])
    assert metrics["accuracy"] == 0.6
    # F1 per class: 2/3, 2/3, 2/3, 0
    assert metrics["macro_f1"] == 0.5
    assert metrics["confusion_matrix"][0] == [1, 1, 0, 0]


def test_identical_photos_stay_in_the_same_fold(tmp_path: Path) -> None:
    samples = []
    for i in range(40):
        path = tmp_path / f"{i}.jpg"
        path.write_bytes(b"same photo" if i in (0, 4) else str(i).encode())
        samples.append((path, i % 4))
    folds = make_folds(samples, n_folds=5, seed=42)
    assert sorted(i for _, val in folds for i in val) == list(range(40))
    for train, val in folds:
        assert not set(train) & set(val)
        assert (0 in val) == (4 in val)
