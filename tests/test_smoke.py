"""The package imports, and the camera check saves a picture or says why not."""

from __future__ import annotations

import types

import numpy as np
import pytest

import plate2dxf
from plate2dxf.capture import realsense
from plate2dxf.cli import hello_camera


def test_package_has_version():
    assert plate2dxf.__version__.count(".") >= 2


class OneShot:
    usb = "3.2"

    def __init__(self, resolution, lock_exposure):
        self.size = resolution

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        pass

    def capture(self):
        return types.SimpleNamespace(image=np.zeros((self.size[1], self.size[0], 3), np.uint8))


def test_hello_camera_saves_a_picture(tmp_path, monkeypatch, capsys):
    monkeypatch.setattr(realsense, "RealSenseCamera", OneShot)
    out = tmp_path / "frame.png"
    assert hello_camera.main(["--out", str(out), "--width", "160", "--height", "120"]) == 0
    assert out.stat().st_size > 0 and "USB 3.2, 160x120" in capsys.readouterr().out


def test_hello_camera_without_a_camera_fails_clearly(tmp_path, monkeypatch):
    def none(*a, **k):
        raise RuntimeError("no device connected")
    monkeypatch.setattr(realsense, "RealSenseCamera", none)
    with pytest.raises(SystemExit, match="no device connected"):
        hello_camera.main(["--out", str(tmp_path / "frame.png")])
