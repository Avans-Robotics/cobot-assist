"""What the depth scan tolerates: one defect at a time on a simulated plate (Phase 9a).

    python scripts/depth_tolerance.py            # prints the table of docs/depth-scan.md

A 900 x 520 mm plate with a cut-out corner, a chamfer and three holes (80 x 80, 80 x 50,
60 x 60 mm), its top 110 mm above the table, seen from four poses about 700 mm above the
table, tilted up to 7 degrees. The base case is what a D435 is expected to give (noise 1 mm
rms at 0.5 m growing with the distance squared, a 50 mm stereo baseline, edges fattened by
2 px, depth in whole mm); every row changes one thing. Camera poses are the true ones except
in the hand-eye rows, where every shot gets the same error in the camera frame.

Pass: outline within 10 mm, plate top within 3 mm, all three holes found and no extra one.
"rejected" means the scan refused the plate (the robot program stops with the reason): right
for the cases that would fail, a false alarm for the others. -v prints the warnings.
"""

from __future__ import annotations

import sys
from dataclasses import replace
from pathlib import Path

import cv2
import numpy as np

from plate2dxf.stitch.depth import DepthShot, run_depth
from plate2dxf.testing.sweep import CameraPose, DepthDefects, intrinsics_matrix, render_depth

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tests"))
from conftest import area_centroid  # noqa: E402
from test_pipeline_e2e import boundary_deviation  # noqa: E402

SIZE = (1280, 720)
K = intrinsics_matrix(SIZE, 69.0)
TOP, THICK = 110.0, 10.0
OUTLINE = np.array([[150, 140], [800, 140], [800, 260], [1050, 260], [1050, 600],
                    [1000, 660], [150, 660]], float)
HOLES = [np.array([[250, 220], [330, 220], [330, 300], [250, 300]], float),
         np.array([[560, 380], [640, 380], [640, 430], [560, 430]], float),
         np.array([[900, 500], [960, 500], [960, 560], [900, 560]], float)]
POSES = [CameraPose(370, 250, 700, 6, -5, 3), CameraPose(830, 250, 710, -5, 6, -8),
         CameraPose(370, 550, 695, 4, 7, 5), CameraPose(830, 550, 705, -7, -4, 10)]
BASE = DepthDefects(noise_mm=1.0, baseline_mm=50.0, fatten_px=2)
OUTLINE_MM, TOP_MM = 10.0, 3.0


def run(defects: DepthDefects = BASE, *, error: np.ndarray | None = None, lift: float = 0.0,
        no_table: bool = False, one_off: np.ndarray | None = None,
        glare: tuple[float, float, float, float] | None = None, **kw) -> dict:
    """One scan: ``error`` is a 4x4 camera-frame error on every pose, ``one_off`` the same on
    the first pose only, ``lift`` raises the cameras, ``no_table`` drops all depth of the
    table, ``glare`` (x0, y0, x1, y1 in W) drops the depth there in every shot."""
    shots = {}
    for i, p in enumerate(POSES):
        p = replace(p, height=p.height + lift)
        d = render_depth(K, p, SIZE, OUTLINE, HOLES, top_mm=TOP, thickness_mm=THICK,
                         defects=defects, seed=i)
        if no_table:
            d[d > (p.height - TOP / 2) / np.cos(np.radians(40))] = 0
        m = np.eye(4)
        m[:3, :3], m[:3, 3] = p.rotation.T, p.centre
        if glare is not None:
            x0, y0, x1, y1 = glare
            box = np.array([[x0, y0], [x1, y0], [x1, y1], [x0, y1]], float)
            hom = K @ np.column_stack([p.rotation[:, 0], p.rotation[:, 1],
                                       p.rotation[:, 2] * -TOP - p.rotation @ p.centre])
            spot = np.zeros(d.shape, np.uint8)
            cv2.fillPoly(spot, [np.round(cv2.perspectiveTransform(
                box.reshape(-1, 1, 2), hom).reshape(-1, 2)).astype(np.int32)], 1)
            d[spot > 0] = 0
        if error is not None:
            m = m @ error
        if one_off is not None and i == 0:
            m = m @ one_off
        shots[f"pose_{i:02d}"] = DepthShot(d, m)
    res = run_depth(shots, K, **kw)
    out = {"ok": res.ok, "outline": None, "hole": None, "found": 0, "extra": 0, "top": None,
           "noise": res.debug["noise_mm"], "disagree": res.debug.get("disagreement"),
           "warnings": res.warnings}
    if res.outline_mm is not None:
        out["outline"] = boundary_deviation(res.outline_mm, OUTLINE)[0]
        out["top"] = res.debug["top_mm"] - TOP
        near = [min((np.linalg.norm(area_centroid(h) - area_centroid(g)) for h in res.holes_mm),
                    default=np.inf) for g in HOLES]
        out["found"] = sum(e < 20 for e in near)
        out["hole"] = max((e for e in near if e < 20), default=None)
        out["extra"] = len(res.holes_mm) - out["found"]
    out["pass"] = bool(res.ok and out["outline"] <= OUTLINE_MM and abs(out["top"]) <= TOP_MM
                       and out["found"] == len(HOLES) and out["extra"] == 0)
    return out


def shift(x=0.0, y=0.0, z=0.0, rx_deg=0.0, rz_deg=0.0) -> np.ndarray:
    m = np.eye(4)
    m[:3, :3] = cv2.Rodrigues(np.radians([rx_deg, 0.0, rz_deg]))[0]
    m[:3, 3] = x, y, z
    return m


def cases() -> list[tuple[str, dict]]:
    d = BASE
    rows = [("perfect depth", {"defects": DepthDefects()}), ("base case", {})]
    rows += [(f"noise {v:g} mm at 0.5 m", {"defects": replace(d, noise_mm=v)})
             for v in (2, 3, 4, 6)]
    rows += [(f"noise 3 mm, tolerance {t:g} mm", {"defects": replace(d, noise_mm=3.0),
                                                  "tol_mm": t}) for t in (8,)]
    rows += [(f"{100 * v:g} % of the pixels lost", {"defects": replace(d, dropout=v)})
             for v in (0.02, 0.05, 0.1, 0.2)]
    rows += [(f"edges fattened {v} px", {"defects": replace(d, fatten_px=v)}) for v in (4, 8)]
    rows += [(f"depth scale {100 * (v - 1):+g} %", {"defects": replace(d, scale=v)})
             for v in (0.98, 0.99, 1.01, 1.02)]
    rows += [(f"cameras {v} mm higher", {"lift": float(v)}) for v in (200, 400)]
    rows += [("table gives no depth", {"no_table": True})]
    rows += [(f"hand-eye {v} mm sideways", {"error": shift(x=v)}) for v in (2, 5, 10, 20)]
    rows += [(f"hand-eye {v} mm along the view", {"error": shift(z=v)}) for v in (2, 5, 10)]
    rows += [(f"hand-eye tilted {v:g} deg", {"error": shift(rx_deg=v)})
             for v in (0.25, 0.5, 1, 2)]
    rows += [(f"hand-eye turned {v:g} deg about the view", {"error": shift(rz_deg=v)})
             for v in (0.5, 1, 2)]
    rows += [(f"one shot {v} mm sideways", {"one_off": shift(x=v)}) for v in (10, 30, 60)]
    rows += [(f"one shot turned {v:g} deg", {"one_off": shift(rz_deg=v)}) for v in (2, 5)]
    rows += [("no depth in a 300 x 150 mm bite at the edge", {"glare": (650, 140, 950, 290)}),
             ("no depth in a 60 mm stripe across", {"glare": (480, 100, 540, 700)}),
             ("no depth in a 20 mm spot on the edge", {"glare": (440, 130, 460, 150)})]
    return rows


def fmt(v, digits: int = 1) -> str:
    return "-" if v is None else f"{v:.{digits}f}"


def main() -> int:
    verbose = "-v" in sys.argv
    print("| Case | Outline (mm) | Hole centre (mm) | Holes | Top error (mm) "
          "| Noise seen (mm) | Disagree (%) | Result |")
    print("|---|---|---|---|---|---|---|---|")
    for name, kw in cases():
        r = run(**kw)
        holes = f"{r['found']}/{len(HOLES)}" + (f" +{r['extra']}" if r["extra"] else "")
        result = "pass" if r["pass"] else ("fail" if r["ok"] else "rejected")
        print(f"| {name} | {fmt(r['outline'])} | {fmt(r['hole'])} | {holes} | "
              f"{'-' if r['top'] is None else format(r['top'], '+.1f')} | {fmt(r['noise'])} | "
              f"{fmt(None if r['disagree'] is None else 100 * r['disagree'])} | {result} |",
              flush=True)
        if verbose and r["warnings"]:
            print("  ", r["warnings"])
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
