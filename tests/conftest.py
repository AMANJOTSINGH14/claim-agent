"""Every test runs with empty, isolated caches: results never depend on what this machine has cached."""
import pytest

from app import cache, catalogue
from app.pricing import fx


@pytest.fixture(autouse=True)
def isolated_caches(tmp_path, monkeypatch):
    monkeypatch.setattr(cache, "ROOT", tmp_path / "cache")
    monkeypatch.setattr(catalogue, "CACHE", tmp_path / "olcache")
    monkeypatch.setattr(fx, "CACHE", tmp_path / "fx")
