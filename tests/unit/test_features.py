"""Image transforms: what the model receives at training time and at serving time."""

import numpy as np
from PIL import Image
import pytest
import torch

from backend.app.main import preprocess_image
from backend.app.monitoring import IMAGE_FEATURES, compute_image_features
from src.data.transforms import get_train_transforms, get_transforms, get_val_test_transforms


@pytest.fixture()
def image() -> Image.Image:
    noise = np.random.default_rng(0).integers(0, 255, (300, 260, 3), dtype=np.uint8)
    return Image.fromarray(noise)


def test_train_transforms_shape_and_type(image: Image.Image) -> None:
    tensor = get_train_transforms()(image)
    assert tuple(tensor.shape) == (3, 224, 224) and tensor.dtype == torch.float32


def test_validation_transforms_are_deterministic(image: Image.Image) -> None:
    transform = get_val_test_transforms()
    assert torch.equal(transform(image), transform(image))


def test_unknown_split_is_rejected() -> None:
    with pytest.raises(ValueError):
        get_transforms("production")


def test_api_preprocessing_matches_validation_preprocessing(image: Image.Image) -> None:
    """A difference here (training/serving skew) would silently lower the accuracy in production."""
    expected = get_val_test_transforms()(image).numpy()
    np.testing.assert_allclose(preprocess_image(image)[0], expected, atol=1e-4)


def test_image_features_react_to_the_image() -> None:
    dark = compute_image_features(Image.new("RGB", (64, 64), (20, 20, 20)))
    red = compute_image_features(Image.new("RGB", (64, 64), (220, 60, 60)))
    assert list(dark) == IMAGE_FEATURES
    assert dark["brightness"] < red["brightness"] and dark["redness"] < red["redness"]
    assert dark["sharpness"] == pytest.approx(0, abs=1e-6)
