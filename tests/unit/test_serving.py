"""Promotion and rollback of the served model."""

from pathlib import Path

import pytest

from src.deployment.serving import current_info, promote, rollback


def test_promote_then_rollback(tmp_path: Path) -> None:
    candidate, serving = tmp_path / "model.onnx", tmp_path / "serving"
    candidate.write_bytes(b"v1")
    first = promote(candidate, serving, registry_version="1")
    candidate.write_bytes(b"v2")
    promote(candidate, serving, registry_version="2")
    assert (serving / "best_model.onnx").read_bytes() == b"v2"

    assert rollback(serving)["registry_version"] == "1"
    assert (serving / "best_model.onnx").read_bytes() == b"v1"
    assert current_info(serving)["model_version"] == first["model_version"]


def test_promoting_the_same_model_twice_keeps_the_rollback_target(tmp_path: Path) -> None:
    candidate, serving = tmp_path / "model.onnx", tmp_path / "serving"
    for content in (b"v1", b"v2", b"v2"):
        candidate.write_bytes(content)
        promote(candidate, serving)
    rollback(serving)
    assert (serving / "best_model.onnx").read_bytes() == b"v1"


def test_rollback_without_previous_model(tmp_path: Path) -> None:
    with pytest.raises(FileNotFoundError):
        rollback(tmp_path)
