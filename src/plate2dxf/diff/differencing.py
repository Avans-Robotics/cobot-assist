"""Two-shot differencing → plate mask (Phase 2).

Turns an (empty, with-plate) BGR pair into a clean binary mask of the plate, with
interior holes punched out (R1.2). Implements:

  * illumination-tolerant differencing in LAB rather than raw BGR subtraction (R2.3),
  * shadow suppression — a cast shadow lowers luminance (L) while leaving chroma
    (a,b) ~unchanged, so such pixels are excluded from the change mask (K6, R2.6),
  * largest-changed-blob = plate; enclosed unchanged regions = holes (R1.2),
  * a confidence signal and operator warnings (R2.6): second large blob ("hand in
    frame"), border clipping, suppressed shadow, low confidence.

Output ``DiffResult.mask`` is uint8 with 255 = plate material and 0 = background
*and* holes, so Phase 4 can recover the outer contour + hole contours by hierarchy.
"""

from __future__ import annotations

from dataclasses import dataclass, field

import cv2
import numpy as np


@dataclass
class DiffResult:
    mask: np.ndarray                       # uint8 HxW; 255 = plate material, 0 = bg/holes
    confidence: float                      # 0.0 .. 1.0
    warnings: list[str] = field(default_factory=list)
    debug: dict = field(default_factory=dict)


def _lab(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_BGR2LAB).astype(np.float32)


UNCHANGED_LEVELS = 40   # per channel: larger raw differences are the plate, not lighting drift


def _align_photometric(empty: np.ndarray, plate: np.ndarray) -> np.ndarray:
    """Robustly map ``empty`` onto ``plate``'s photometry, per channel (out = a*empty + b).

    Removes a residual global exposure / white-balance shift between the two shots so
    only the genuinely-changed region (the plate) survives differencing (R2.3/R2.6b).
    Uses robust median/MAD statistics, which the dominant unchanged background drives
    (the plate is a minority of pixels): the gain ``a`` matches background spread and the
    offset ``b`` matches background level. On a flat (low-texture) background the spread
    is ~0, so it degrades gracefully to pure offset matching (``a≈1``) rather than the
    ill-conditioned gain a least-squares fit would produce.

    (The primary fix for the D435 is locking exposure; this is the backstop for residual
    drift. It cannot recover detail destroyed by a badly under/over-exposed shot.)
    """
    E = empty.reshape(-1, 3).astype(np.float64)
    P = plate.reshape(-1, 3).astype(np.float64)
    # Statistics from pixels that look unchanged only: with a large plate (e.g. marker
    # sheets lying on it) the plate pixels inflated the plate shot's spread and gave a
    # gain of 1.6-1.75 on textured backgrounds, which then read as a large "shadow".
    still = (np.abs(P - E) < UNCHANGED_LEVELS).all(axis=1)
    if still.sum() >= 0.1 * len(E):
        E_fit, P_fit = E[still], P[still]
    else:
        E_fit, P_fit = E, P
    out = np.empty_like(E)
    for c in range(3):
        x, y = E_fit[:, c], P_fit[:, c]
        mx, my = np.median(x), np.median(y)
        madx = np.median(np.abs(x - mx))
        mady = np.median(np.abs(y - my))
        a = float(np.clip(mady / madx, 0.2, 5.0)) if madx > 1.0 else 1.0
        b = my - a * mx
        out[:, c] = a * E[:, c] + b
    return np.clip(out, 0, 255).reshape(empty.shape).astype(np.uint8)


def _fill_external(binary: np.ndarray) -> np.ndarray:
    """Return the solid region bounded by the external contours of ``binary``."""
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    solid = np.zeros_like(binary)
    if contours:
        cv2.drawContours(solid, contours, -1, 255, thickness=cv2.FILLED)
    return solid


def _touches_border(component: np.ndarray) -> bool:
    return bool(component[0, :].any() or component[-1, :].any()
                or component[:, 0].any() or component[:, -1].any())


def plate_mask_from_pair(
    empty: np.ndarray,
    plate: np.ndarray,
    *,
    diff_thresh: int = 25,
    min_area_frac: float = 0.01,
    shadow_suppression: bool = True,
    shadow_lum_drop: float = 12.0,
    shadow_chroma_tol: float = 10.0,
    normalize_illumination: bool = True,
) -> DiffResult:
    """Compute the plate mask from a two-shot pair.

    Confidence heuristic (documented): starts at 1.0 and is reduced by
      * the area ratio of the second-largest changed blob to the plate (hand/object),
      * half the suppressed-shadow area as a fraction of the plate,
      * the fraction of "ambiguous" pixels whose change score sits within ±25% of
        ``diff_thresh`` (a fuzzy, noisy boundary lowers confidence),
    then clipped to [0, 1].
    """
    if empty.shape != plate.shape:
        raise ValueError(f"frame shape mismatch: {empty.shape} vs {plate.shape}")
    h, w = empty.shape[:2]
    image_area = float(h * w)
    warnings: list[str] = []

    empty_used = _align_photometric(empty, plate) if normalize_illumination else empty
    le, lp = _lab(empty_used), _lab(plate)
    dL = lp[..., 0] - le[..., 0]
    dA = lp[..., 1] - le[..., 1]
    dB = lp[..., 2] - le[..., 2]
    chroma = np.sqrt(dA * dA + dB * dB)
    score = np.sqrt(dL * dL + dA * dA + dB * dB)  # LAB delta-E-like change

    changed = (score > diff_thresh).astype(np.uint8) * 255

    shadow = np.zeros((h, w), np.uint8)
    if shadow_suppression:
        shadow = (((dL < -shadow_lum_drop) & (chroma < shadow_chroma_tol))
                  .astype(np.uint8) * 255)
        changed = cv2.bitwise_and(changed, cv2.bitwise_not(shadow))

    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5))
    clean = cv2.morphologyEx(changed, cv2.MORPH_OPEN, kernel)
    clean = cv2.morphologyEx(clean, cv2.MORPH_CLOSE, kernel)

    n, labels, stats, _ = cv2.connectedComponentsWithStats(clean, connectivity=8)
    debug = {
        "empty_aligned": empty_used,
        "score": np.clip(score, 0, 255).astype(np.uint8),
        "changed_raw": changed,
        "shadow": shadow,
        "clean": clean,
    }

    if n <= 1:
        warnings.append("No change detected between the two frames.")
        return DiffResult(mask=np.zeros((h, w), np.uint8), confidence=0.0,
                          warnings=warnings, debug={**debug, "solid": np.zeros((h, w), np.uint8)})

    areas = stats[1:, cv2.CC_STAT_AREA]
    order = np.argsort(areas)[::-1]
    largest_label = int(order[0]) + 1
    largest_area = float(areas[order[0]])
    second_area = float(areas[order[1]]) if len(order) > 1 else 0.0

    if largest_area < min_area_frac * image_area:
        warnings.append("Largest changed region is too small to be a plate.")
        return DiffResult(mask=np.zeros((h, w), np.uint8), confidence=0.0,
                          warnings=warnings, debug={**debug, "solid": np.zeros((h, w), np.uint8)})

    plate_cc = (labels == largest_label).astype(np.uint8) * 255
    solid = _fill_external(plate_cc)
    # Plate material = changed pixels inside the solid outline; holes (unchanged
    # interior) stay 0.
    mask = cv2.bitwise_and(solid, clean)

    # --- confidence + warnings ---
    # Confidence reflects genuine *mask quality*, not the mere presence of a
    # (correctly) suppressed shadow. Two penalties:
    #   * competing: a second large changed blob (which is the plate? — ambiguous),
    #   * amb_in_plate: near-threshold "fuzzy" pixels *inside the detected plate*
    #     (uncertain edges/interior). Background ambiguity and suppressed shadow are
    #     reported as warnings only — they do not drive confidence to zero.
    second_ratio = second_area / largest_area if largest_area else 0.0
    shadow_frac = float((shadow > 0).sum()) / largest_area if largest_area else 0.0
    ambiguous = (score > diff_thresh * 0.6) & (score < diff_thresh * 1.4)
    amb_in_plate = (float((ambiguous & (solid > 0)).sum()) / largest_area
                    if largest_area else 0.0)

    competing = min(second_ratio, 1.0)
    confidence = float(np.clip(1.0 - competing - min(amb_in_plate, 0.6), 0.0, 1.0))

    if second_ratio > 0.1:
        warnings.append(
            "A second large changed region was found — an object or the operator's "
            "hand may be in the with-plate frame (R2.6c)."
        )
    if _touches_border(plate_cc):
        warnings.append("Plate touches the image border; it may be clipped.")
    if shadow_suppression and shadow_frac > 0.2:
        warnings.append("A large shadow was detected and suppressed (K6).")
    if confidence < 0.5:
        warnings.append(
            "Low-confidence mask; consider re-capturing or the single-shot fallback (R2.5)."
        )

    debug["solid"] = solid
    debug["mask"] = mask
    return DiffResult(mask=mask, confidence=confidence, warnings=warnings, debug=debug)
