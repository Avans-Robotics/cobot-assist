"""Tests for the two_shot CLI (Phase 1)."""

from __future__ import annotations

import cv2

from plate2dxf.cli import two_shot
from plate2dxf.testing import make_scene


def test_two_shot_synthetic_writes_pair(tmp_path):
    out = tmp_path / "run"
    rc = two_shot.main(["--source", "synthetic", "--out-dir", str(out)])
    assert rc == 0
    assert (out / "empty.png").exists()
    assert (out / "plate.png").exists()
    assert (out / "empty.png.json").exists()


def test_two_shot_file_source(tmp_path):
    scene = make_scene(seed=5)
    cv2.imwrite(str(tmp_path / "e.png"), scene.empty)
    cv2.imwrite(str(tmp_path / "p.png"), scene.plate)
    out = tmp_path / "run"
    rc = two_shot.main(["--source", "file", "--empty", str(tmp_path / "e.png"),
                        "--plate", str(tmp_path / "p.png"), "--out-dir", str(out)])
    assert rc == 0
    assert (out / "plate.png").exists()
