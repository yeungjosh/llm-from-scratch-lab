"""Tests for scripts/download_data.py: skip-if-present and no partial files."""

import importlib.util
from pathlib import Path

import pytest

SCRIPT = Path(__file__).resolve().parents[1] / "scripts" / "download_data.py"
spec = importlib.util.spec_from_file_location("download_data", SCRIPT)
download_data = importlib.util.module_from_spec(spec)
spec.loader.exec_module(download_data)


def test_existing_file_is_skipped(tmp_path, monkeypatch):
    dest = tmp_path / "f.txt"
    dest.write_text("old")

    def boom(*a, **k):
        raise AssertionError("should not download")

    monkeypatch.setattr(download_data.urllib.request, "urlretrieve", boom)
    download_data._download("http://x/f.txt", dest)
    assert dest.read_text() == "old"


def test_successful_download_leaves_no_part_file(tmp_path, monkeypatch):
    def fake(url, target):
        Path(target).write_text("data")

    monkeypatch.setattr(download_data.urllib.request, "urlretrieve", fake)
    dest = tmp_path / "sub" / "f.txt"
    download_data._download("http://x/f.txt", dest)
    assert dest.read_text() == "data"
    assert list(dest.parent.iterdir()) == [dest]


def test_interrupted_download_leaves_no_dest_or_part(tmp_path, monkeypatch):
    def fake(url, target):
        Path(target).write_text("trunc")
        raise OSError("connection reset")

    monkeypatch.setattr(download_data.urllib.request, "urlretrieve", fake)
    dest = tmp_path / "f.txt"
    with pytest.raises(OSError):
        download_data._download("http://x/f.txt", dest)
    assert not dest.exists()
    assert list(tmp_path.iterdir()) == []
