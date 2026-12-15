"""Tests for plate2dxf.capture.Frame."""

from __future__ import annotations

import numpy as np
import pytest

from plate2dxf.capture import Frame


def _img(h=4, w=6):
    return np.zeros((h, w, 3), dtype=np.uint8)


def test_resolution_and_dims():
    f = Frame(image=_img(4, 6), source="test")
    assert f.resolution == (6, 4)
    assert (f.width, f.height) == (6, 4)


@pytest.mark.parametrize("bad", [
    np.zeros((4, 6), dtype=np.uint8),          # 2D
    np.zeros((4, 6, 4), dtype=np.uint8),       # 4 channels
    np.zeros((4, 6, 3), dtype=np.float32),     # wrong dtype
])
def test_invalid_images_rejected(bad):
    with pytest.raises(ValueError):
        Frame(image=bad)


def test_save_load_roundtrip_with_sidecar(tmp_path):
    img = (np.random.default_rng(0).integers(0, 256, (10, 12, 3))).astype(np.uint8)
    f = Frame(image=img, timestamp=123.0, source="synthetic", meta={"exposure": 7})
    path = f.save(tmp_path / "frame.png")
    assert path.exists()
    assert path.with_suffix(".png.json").exists()

    loaded = Frame.load(path)
    assert loaded.resolution == f.resolution
    assert loaded.timestamp == 123.0
    assert loaded.source == "synthetic"
    assert loaded.meta.get("exposure") == 7
    # PNG is lossless -> pixels identical.
    assert np.array_equal(loaded.image, img)


def test_load_missing_file_raises(tmp_path):
    with pytest.raises(FileNotFoundError):
        Frame.load(tmp_path / "nope.png")
