"""Camera interface (Phase 1).

A minimal abstract backend so the two-shot workflow and the rest of the pipeline
are agnostic to whether frames come from a RealSense D435, image files, or the
synthetic generator.
"""

from __future__ import annotations

from abc import ABC, abstractmethod

from .frame import Frame


class Camera(ABC):
    """Abstract capture device. Use as a context manager to ensure ``close()``."""

    @abstractmethod
    def capture(self) -> Frame:
        """Grab and return a single :class:`Frame`."""

    def close(self) -> None:  # noqa: B027 - intentional optional override
        """Release any resources. Default no-op."""

    def __enter__(self) -> Camera:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
