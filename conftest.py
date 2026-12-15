"""Shared by all the tests."""

import pytest


@pytest.fixture(autouse=True)
def isolated_logs(tmp_path_factory: pytest.TempPathFactory, monkeypatch: pytest.MonkeyPatch) -> None:
    """Keep the test predictions out of the real monitoring logs."""
    monkeypatch.setenv("MONITORING_LOG_DIR", str(tmp_path_factory.mktemp("logs")))
