"""Marker-sheet manifest (Phase 6a; R2.2).

Several printed sheets can be in view at once (multi-sheet calibration, sweep
calibration). ArUco detection is keyed by marker id, so every sheet carries a disjoint
id range and the manifest records which ids belong to which sheet plus each sheet's
own layout (mm, TL,TR,BR,BL, y-down). Where the sheets lie on the plane is unknown and
solved for later (docs/sweep-design.md).

``boards.json`` schema::

    {"dictionary": "DICT_4X4_50", "marker_mm": 50.0,
     "sheets": {"0": {"ids": [0, 1, 2, 3], "layout": {"0": [[x, y] * 4], ...}}, ...}}
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class SheetSet:
    dictionary: str
    marker_mm: float
    sheets: dict[int, dict[int, np.ndarray]]   # sheet id -> {marker id -> (4,2) mm}

    def sheet_of(self, marker_id: int) -> int | None:
        """The sheet a marker id belongs to, or None for an unknown id."""
        for sheet_id, layout in self.sheets.items():
            if marker_id in layout:
                return sheet_id
        return None


def save_sheet_manifest(path: str | Path, sheet_set: SheetSet) -> Path:
    data = {
        "dictionary": sheet_set.dictionary,
        "marker_mm": float(sheet_set.marker_mm),
        "sheets": {
            str(sid): {"ids": sorted(int(m) for m in layout),
                       "layout": {str(m): np.asarray(c, dtype=float).tolist()
                                  for m, c in layout.items()}}
            for sid, layout in sheet_set.sheets.items()
        },
    }
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def load_sheet_manifest(path: str | Path) -> SheetSet:
    """Load ``boards.json``; raises ValueError for a malformed manifest or duplicate ids
    across sheets."""
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: not a sheet manifest (expected a JSON object)")
    return _parse_manifest(data, path)


def load_board(path: str | Path) -> SheetSet | dict[int, np.ndarray]:
    """Load a ``--board`` / "Board JSON" file in either format (Phase 6b).

    A ``boards.json`` sheet manifest (has a "sheets" key) gives a :class:`SheetSet`;
    anything else is a one-board layout ``{id: [[x,y]*4]}`` mm, returned as a dict.
    Raises ValueError with the file name for malformed content.
    """
    data = json.loads(Path(path).read_text())
    if not isinstance(data, dict):
        raise ValueError(f"{path}: expected a JSON object (board layout or sheet manifest)")
    if "sheets" in data:
        return _parse_manifest(data, path)
    try:
        return {int(k): np.asarray(v, dtype=float).reshape(4, 2) for k, v in data.items()}
    except (TypeError, ValueError) as exc:
        raise ValueError(f"{path}: not a board layout {{id: [[x, y] * 4]}} in mm") from exc


def _parse_manifest(data: dict, source) -> SheetSet:
    missing = [key for key in ("dictionary", "marker_mm", "sheets") if key not in data]
    if missing:
        raise ValueError(f"{source}: sheet manifest is missing {', '.join(missing)}")
    if not data["sheets"]:
        raise ValueError(f"{source}: sheet manifest lists no sheets")
    if not isinstance(data["dictionary"], str) or getattr(cv2.aruco, data["dictionary"],
                                                          None) is None:
        raise ValueError(f"{source}: unknown ArUco dictionary {data['dictionary']!r}")
    try:
        marker_mm = float(data["marker_mm"])
    except (TypeError, ValueError):
        marker_mm = float("nan")
    if not math.isfinite(marker_mm) or marker_mm <= 0:
        raise ValueError(f"{source}: marker_mm must be a positive number of mm, "
                         f"got {data['marker_mm']!r}")
    sheets: dict[int, dict[int, np.ndarray]] = {}
    seen: set[int] = set()
    for sid, sheet in data["sheets"].items():
        try:
            layout = {int(m): np.asarray(c, dtype=np.float64).reshape(4, 2)
                      for m, c in sheet["layout"].items()}
        except (KeyError, TypeError, ValueError, AttributeError) as exc:
            raise ValueError(
                f"{source}: sheet {sid} needs a layout {{id: [[x, y] * 4]}} in mm") from exc
        dup = seen & layout.keys()
        if dup:
            raise ValueError(f"marker ids {sorted(dup)} appear on more than one sheet")
        seen |= layout.keys()
        sheets[int(sid)] = layout
    return SheetSet(dictionary=data["dictionary"], marker_mm=marker_mm,
                    sheets=sheets)
