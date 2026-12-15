"""Operator review overlay (Phase 5; R1.5).

Draws the detected geometry and warnings over the with-plate image so a human can
see whether detection is correct. The GUI (:mod:`plate2dxf.app`) asks for the accept and
only then exports. Light editing of contours (F1) stays deferred.
"""

from __future__ import annotations

from pathlib import Path

import cv2
import numpy as np

from ..pipeline import PipelineResult

_FONT = cv2.FONT_HERSHEY_SIMPLEX
_GREEN = (0, 200, 0)
_RED = (0, 0, 255)


def _put_text(img: np.ndarray, text: str, org: tuple[int, int]) -> None:
    # outlined text for legibility on any background
    cv2.putText(img, text, org, _FONT, 0.6, (0, 0, 0), 3, cv2.LINE_AA)
    cv2.putText(img, text, org, _FONT, 0.6, (255, 255, 255), 1, cv2.LINE_AA)


def draw_overlay(image: np.ndarray, result: PipelineResult,
                 *, max_warnings: int = 4) -> np.ndarray:
    """Return a copy of ``image`` with detected outline/holes + status drawn on it."""
    vis = image.copy()
    if result.outline_px is not None:
        cv2.polylines(vis, [result.outline_px.astype(np.int32)], True, _GREEN, 2)
    for hole in result.holes_px:
        cv2.polylines(vis, [hole.astype(np.int32)], True, _RED, 2)

    lines = [f"ok={result.ok}  confidence={result.confidence:.2f}  "
             f"holes={len(result.holes_px)}"]
    if result.calibration is not None:
        lines.append(f"markers={result.calibration.detected_ids}  "
                     f"residual={result.calibration.residual_mm:.2f}mm")
    lines += ["! " + w for w in result.warnings[:max_warnings]]

    y = 26
    for line in lines:
        _put_text(vis, line, (10, y))
        y += 26
    return vis


def montage(tiles: list[tuple[str, np.ndarray]], cols: int = 4, height: int = 240) -> np.ndarray:
    """Lay out labelled (name, image) tiles into a grid for QA. Grayscale tiles are
    promoted to BGR; all tiles are scaled to a common height."""
    def _tile(img: np.ndarray, text: str) -> np.ndarray:
        if img.ndim == 2:
            img = cv2.cvtColor(img, cv2.COLOR_GRAY2BGR)
        scale = height / img.shape[0]
        img = cv2.resize(img, (max(1, int(img.shape[1] * scale)), height))
        cv2.rectangle(img, (0, 0), (img.shape[1], 24), (0, 0, 0), -1)
        cv2.putText(img, text, (6, 17), _FONT, 0.55, (255, 255, 255), 1, cv2.LINE_AA)
        return img

    if not tiles:
        return np.zeros((height, height, 3), np.uint8)
    imgs = [_tile(im, t) for t, im in tiles]
    rows = []
    for i in range(0, len(imgs), cols):
        row = imgs[i:i + cols]
        while len(row) < cols:
            row.append(np.zeros_like(imgs[0]))
        rows.append(np.hstack(row))
    return np.vstack(rows)


def save_debug(result: PipelineResult, out_dir: str | Path,
               source_image: np.ndarray | None = None) -> Path:
    """Write the pipeline's intermediate diff stages, a montage, and (if given) the
    review overlay to ``out_dir``, for tuning on real plates (Phase 2)."""
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    order = ["empty_aligned", "score", "changed_raw", "shadow", "clean", "solid", "mask"]
    tiles: list[tuple[str, np.ndarray]] = []
    for key in order:
        img = result.debug.get(key)
        if img is not None:
            cv2.imwrite(str(out / f"{key}.png"), img)
            tiles.append((key, img))
    if source_image is not None:
        overlay = draw_overlay(source_image, result)
        cv2.imwrite(str(out / "overlay.png"), overlay)
        tiles.append(("overlay", overlay))
    cv2.imwrite(str(out / "montage.png"), montage(tiles))
    return out
