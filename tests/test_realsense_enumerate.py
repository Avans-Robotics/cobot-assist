"""Tests for hardware-free RealSense device enumeration (Phase 7 camera dropdown).

``list_realsense_devices()`` must never raise — it underpins the GUI's camera
dropdown / "no camera" notice — so it returns an empty list when ``pyrealsense2`` is
missing (the state on this dev host) or when the driver enumeration fails.
"""

from __future__ import annotations

import builtins

import pytest

from plate2dxf.capture.realsense import list_realsense_devices


def test_returns_empty_when_pyrealsense_absent(monkeypatch):
    """No optional extra installed -> empty list, no ImportError leaks out."""
    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "pyrealsense2":
            raise ImportError("no pyrealsense2")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)
    assert list_realsense_devices() == []


def test_enumerates_mocked_devices(monkeypatch):
    """With a stubbed pyrealsense2, devices are reported as {serial, name} dicts."""
    import sys
    import types

    class _Dev:
        def __init__(self, serial, name):
            self._info = {"serial_number": serial, "name": name}

        def get_info(self, key):
            return self._info[key]

    class _Ctx:
        def query_devices(self):
            return [_Dev("123", "Intel RealSense D435"),
                    _Dev("456", "Intel RealSense D435")]

    fake_rs = types.SimpleNamespace(
        context=lambda: _Ctx(),
        camera_info=types.SimpleNamespace(serial_number="serial_number", name="name"),
    )
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)

    devices = list_realsense_devices()
    assert devices == [
        {"serial": "123", "name": "Intel RealSense D435"},
        {"serial": "456", "name": "Intel RealSense D435"},
    ]


def test_enumeration_error_is_swallowed(monkeypatch):
    """A driver/backend hiccup during query -> empty list, never an exception."""
    import sys
    import types

    def _boom():
        raise RuntimeError("backend error")

    fake_rs = types.SimpleNamespace(context=_boom, camera_info=types.SimpleNamespace())
    monkeypatch.setitem(sys.modules, "pyrealsense2", fake_rs)
    assert list_realsense_devices() == []


def test_usb2_link_lowers_the_frame_rates_only():
    """Measured on a D435 at USB 2.1: colour 1280x720 at 15 fps and depth 848x480 at 10 fps
    stream together; 30 fps is not offered there."""
    from plate2dxf.capture.realsense import stream_fps

    assert stream_fps("3.2", 30) == (30, 30)
    assert stream_fps(None, 30) == (30, 30)
    assert stream_fps("2.1", 30) == (15, 10)
    assert stream_fps("2.0", 6) == (6, 6)


def test_controller_list_cameras_delegates():
    """Controller.list_cameras() is the GUI's hook and must not raise here."""
    from plate2dxf.app import Controller

    assert Controller.list_cameras() == list_realsense_devices()


if __name__ == "__main__":  # pragma: no cover
    pytest.main([__file__, "-v"])
