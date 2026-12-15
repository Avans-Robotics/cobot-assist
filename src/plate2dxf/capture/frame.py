"""Frame: a captured image plus minimal metadata (Phase 1).

Everything downstream consumes a ``Frame`` (or just its ``.image`` BGR array), so
the pipeline never depends on the capture hardware directly.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from pathlib import Path

import cv2
import numpy as np


@dataclass
class Frame:
    """A single BGR image with capture metadata.

    Attributes:
        image: HxWx3 uint8 BGR array (OpenCV convention).
        timestamp: epoch seconds when captured.
        source: backend label ("realsense", "file:<name>", "synthetic", ...).
        meta: extra free-form metadata (exposure, pose, etc.).
    """

    image: np.ndarray
    timestamp: float = field(default_factory=time.time)
    source: str = "unknown"
    meta: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not isinstance(self.image, np.ndarray) or self.image.ndim != 3:
            raise ValueError("Frame.image must be an HxWx3 ndarray")
        if self.image.shape[2] != 3:
            raise ValueError("Frame.image must have 3 channels (BGR)")
        if self.image.dtype != np.uint8:
            raise ValueError("Frame.image must be uint8")

    @property
    def resolution(self) -> tuple[int, int]:
        """(width, height) in pixels."""
        h, w = self.image.shape[:2]
        return (w, h)

    @property
    def width(self) -> int:
        return self.image.shape[1]

    @property
    def height(self) -> int:
        return self.image.shape[0]

    def metadata(self) -> dict:
        """JSON-serialisable metadata dict (no pixel data)."""
        w, h = self.resolution
        return {
            "timestamp": self.timestamp,
            "source": self.source,
            "width": w,
            "height": h,
            **self.meta,
        }

    def save(self, path: str | Path) -> Path:
        """Write the image to ``path`` and a ``.json`` sidecar.

        Returns the image path written.
        """
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        if not cv2.imwrite(str(path), self.image):
            raise OSError(f"Failed to write image to {path}")
        sidecar = path.with_suffix(path.suffix + ".json")
        sidecar.write_text(json.dumps(self.metadata(), indent=2))
        return path

    @classmethod
    def load(cls, path: str | Path) -> Frame:
        """Load a Frame from an image file, reading a ``.json`` sidecar if present."""
        path = Path(path)
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise FileNotFoundError(f"Could not read image: {path}")
        meta: dict = {}
        timestamp = path.stat().st_mtime
        source = f"file:{path.name}"
        sidecar = path.with_suffix(path.suffix + ".json")
        if sidecar.exists():
            data = json.loads(sidecar.read_text())
            timestamp = data.get("timestamp", timestamp)
            source = data.get("source", source)
            meta = {k: v for k, v in data.items()
                    if k not in {"timestamp", "source", "width", "height"}}
        return cls(image=image, timestamp=timestamp, source=source, meta=meta)
