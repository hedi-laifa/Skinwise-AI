"""Dataset split and ingestion."""

from collections import Counter
from pathlib import Path

from PIL import Image
import pytest

from src.data.dataset import ACNE04Dataset, CorruptImageError, INGESTED_PREFIX, stratified_split_samples
from src.data.ingest import ingest


@pytest.fixture()
def samples() -> list:
    return [(Path(f"c{label}/{i}.jpg"), label) for label, n in enumerate((100, 120, 40, 20)) for i in range(n)]


def _save(path: Path, color: tuple) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    Image.new("RGB", (32, 32), color).save(path)


def test_split_has_no_leakage_and_loses_nothing(samples: list) -> None:
    splits = [set(s) for s in stratified_split_samples(samples)]
    assert sum(len(s) for s in splits) == len(samples)
    assert set.union(*splits) == set(samples)


def test_split_is_reproducible_and_stratified(samples: list) -> None:
    first, second = stratified_split_samples(samples, seed=42), stratified_split_samples(samples, seed=42)
    assert first == second
    train = Counter(label for _, label in first[0])
    assert train == {0: 70, 1: 84, 2: 28, 3: 14}


def test_split_rejects_ratios_that_do_not_sum_to_one(samples: list) -> None:
    with pytest.raises(ValueError):
        stratified_split_samples(samples, train_ratio=0.8, val_ratio=0.3, test_ratio=0.1)


def test_ingested_photos_never_change_the_test_split(samples: list) -> None:
    new = [(Path(f"c0/{INGESTED_PREFIX}{i}.jpg"), 0) for i in range(50)]
    before, after = stratified_split_samples(samples), stratified_split_samples(samples + new)
    assert after[2] == before[2]
    assert set(new) <= set(after[0]) | set(after[1])
    assert set(before[0]) <= set(after[0])


def test_dataset_reads_labels_from_folders_and_skips_duplicates_folder(tmp_path: Path) -> None:
    for label in range(4):
        _save(tmp_path / f"acne{label}_1024" / "a.jpg", (label * 50, 0, 0))
    _save(tmp_path / "all_1024" / "a.jpg", (0, 0, 0))
    dataset = ACNE04Dataset(tmp_path)
    assert [label for _, label in dataset.samples] == [0, 1, 2, 3]
    tensor, label = dataset[2]
    assert tuple(tensor.shape) == (3, 224, 224) and label == 2


def test_corrupt_image_raises(tmp_path: Path) -> None:
    bad = tmp_path / "bad.jpg"
    bad.write_bytes(b"not an image")
    with pytest.raises(CorruptImageError):
        ACNE04Dataset(tmp_path, samples=[(bad, 0)])[0]


def test_ingest_accepts_new_photos_and_rejects_the_others(tmp_path: Path) -> None:
    incoming, dataset = tmp_path / "incoming", tmp_path / "dataset"
    _save(dataset / "acne0_1024" / "known.png", (1, 2, 3))
    _save(incoming / "severe" / "new.png", (200, 0, 0))
    _save(incoming / "mild" / "duplicate.png", (1, 2, 3))
    (incoming / "mild" / "broken.jpg").write_bytes(b"broken")
    assert ingest(incoming, dataset) == {"accepted": 1, "rejected": 2}
    assert len(list((dataset / "acne2_1024").glob(f"{INGESTED_PREFIX}*.png"))) == 1
    assert len(list((incoming / "_rejected").iterdir())) == 2
    assert ingest(incoming, dataset) == {"accepted": 0, "rejected": 0}
