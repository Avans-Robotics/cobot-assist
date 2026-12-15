"""Desktop application (Phase 7; D1: PySide6).

A thin GUI over the proven pipeline. The non-Qt :class:`~plate2dxf.app.controller.Controller`
holds all state and orchestration and is fully unit-testable without a display; the Qt
widgets in :mod:`plate2dxf.app.main_window` only observe and drive it.
"""

from .controller import Controller, PipelineParams

__all__ = ["Controller", "PipelineParams"]
