"""plate2dxf-depth-report: what the depth of a saved scan shows (Phase 9a).

    plate2dxf-depth-report data/scans/plate-20261208-103000-002 --calib data/scans/sweep_calib.json
    plate2dxf-depth-report data/depth_probe/white_100mm          # no robot: each shot alone

A scan folder holds ``<pose>.png``, ``<pose>.depth.png``, ``poses.jsonl`` and
``intrinsics.json``, as the scan server and scripts/depth_probe.py write them.

With ``--calib`` (a sweep calibration with a robot frame) and flange poses in the scan, the
shots are merged as the scan server does, and the report adds per shot where it sees the
table and the plate: their spread over the shots is the hand-eye error in height.

Without, every shot is taken alone and the table is found in its own depth (the farthest
large plane): plate height above the table, plate size and holes can be held against a
ruler, with no robot and no calibration.

Prints the numbers as JSON, and writes them with pictures to ``<scan>/depth_report/``:
``<pose>.depth.jpg`` (depth in colour, black = no depth) and ``plate_<name>.jpg`` (the
outline and holes found, on the mosaic). Look at the pictures before believing the numbers.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..cobot.handeye import camera_to_table
from ..stitch.depth import MIN_HEIGHT_MM, TABLE_BAND_MM, TOL_MM, DepthShot, _heights, run_depth
from ..stitch.sweep import load_intrinsics, load_sweep_calibration

PLANE_TOL_MM = 5.0     # points this close to a plane belong to it (table search)
PARALLEL_DEG = 5.0     # two planes within this angle are both "flat on the table"


def load_scan(scan_dir: Path) -> tuple[dict[str, dict], np.ndarray]:
    """Shots of a scan folder: name -> {depth_mm, image, flange_pose}; and K."""
    path = scan_dir / "poses.jsonl"
    if not path.exists():
        raise ValueError(f"{scan_dir}: no poses.jsonl, not a scan folder")
    k, _ = load_intrinsics(scan_dir / "intrinsics.json")
    shots = {}
    for rec in map(json.loads, path.read_text().splitlines()):
        n = rec["pose_name"]
        d = cv2.imread(str(scan_dir / f"{n}.depth.png"), cv2.IMREAD_UNCHANGED)
        if d is None or "depth_unit_mm" not in rec:
            raise ValueError(f"{scan_dir}: shot {n} has no depth")
        shots[n] = {"depth_mm": d.astype(np.float32) * float(rec["depth_unit_mm"]),
                    "image": cv2.imread(str(scan_dir / f"{n}.png"), cv2.IMREAD_COLOR),
                    "flange_pose": rec.get("flange_pose")}
    if not shots:
        raise ValueError(f"{scan_dir}: no shots")
    return shots, k


def table_frame(depth_mm: np.ndarray, k: np.ndarray, seed: int = 0) -> np.ndarray | None:
    """Camera -> W (4x4, mm) from the depth alone: W's z = 0 is the table, taken as the
    farthest of the (at most two, parallel) largest planes in view; z points into it, x
    along the image x, the origin under the camera. None when no plane is found."""
    d = depth_mm[::8, ::8]
    v, u = np.nonzero(d > 0)
    z = d[v, u].astype(np.float64)
    pts = np.c_[(u * 8 - k[0, 2]) / k[0, 0] * z, (v * 8 - k[1, 2]) / k[1, 1] * z, z]
    rng = np.random.default_rng(seed)
    planes, rest = [], pts
    for _ in range(2):
        if len(rest) < 300:
            break
        best = None
        for _ in range(300):
            a, b, c = rest[rng.choice(len(rest), 3, replace=False)]
            n = np.cross(b - a, c - a)
            if np.linalg.norm(n) < 1e-6:
                continue
            n /= np.linalg.norm(n)
            inl = np.abs((rest - a) @ n) < PLANE_TOL_MM
            if best is None or inl.sum() > best.sum():
                best = inl
        if best is None or best.sum() < 0.1 * len(pts):
            break
        q = rest[best]
        n = np.linalg.svd(q - q.mean(0), full_matrices=False)[2][2]
        n = n if n[2] > 0 else -n                # away from the camera: into the table
        planes.append((n, float(n @ q.mean(0))))
        rest = rest[~best]
    if not planes:
        return None
    n, dist = planes[0]
    if len(planes) == 2 and planes[1][1] > dist and \
            abs(planes[1][0] @ n) > np.cos(np.radians(PARALLEL_DEG)):
        n, dist = planes[1]                      # the plate was the larger plane
    x = np.array([1.0, 0.0, 0.0]) - n[0] * n
    x /= np.linalg.norm(x)
    m = np.eye(4)
    m[:3, :3] = np.vstack([x, np.cross(n, x), n])
    m[:3, 3] = -m[:3, :3] @ (n * dist)
    return m


def _round(v, nd: int = 1):
    return None if v is None else round(float(v), nd)


def _plate_numbers(res) -> dict:
    out = {"ok": res.ok, "warnings": res.warnings,
           **{k: _round(res.debug.get(k), 2) for k in ("top_mm", "table_mm", "tilt_mm",
                                                         "noise_mm")}}
    if res.outline_mm is not None:
        rect = cv2.minAreaRect(res.outline_mm.astype(np.float32))
        out["size_mm"] = sorted((_round(v) for v in rect[1]), reverse=True)
        out["holes"] = [{"x": _round(h.mean(0)[0]), "y": _round(h.mean(0)[1]),
                         "size_mm": sorted((_round(v) for v in
                                            cv2.minAreaRect(h.astype(np.float32))[1]),
                                           reverse=True)} for h in res.holes_mm]
    return out


def _draw(res, path: Path) -> None:
    if res.outline_px is None or "mosaic" not in res.debug:
        return
    img = res.debug["mosaic"].copy()
    cv2.polylines(img, [np.round(res.outline_px).astype(np.int32)], True, (0, 0, 255), 2)
    for hole in res.holes_px:
        cv2.polylines(img, [np.round(hole).astype(np.int32)], True, (255, 0, 0), 2)
    cv2.imwrite(str(path), img)


def _depth_picture(depth_mm: np.ndarray) -> np.ndarray:
    valid = depth_mm > 0
    if not valid.any():
        return np.zeros((*depth_mm.shape, 3), np.uint8)
    lo, hi = np.percentile(depth_mm[valid], [1, 99])
    g = np.clip((depth_mm - lo) / max(hi - lo, 1.0) * 255, 0, 255).astype(np.uint8)
    img = cv2.applyColorMap(g, cv2.COLORMAP_TURBO)
    img[~valid] = 0
    return img


def report(scan_dir: Path, calib_path: Path | None = None, *, tol_mm: float = TOL_MM,
           min_height_mm: float = MIN_HEIGHT_MM) -> dict:
    scan_dir = Path(scan_dir)
    shots, k = load_scan(scan_dir)
    out_dir = scan_dir / "depth_report"
    out_dir.mkdir(exist_ok=True)
    frame = None if calib_path is None else load_sweep_calibration(calib_path).robot
    if calib_path is not None and not frame:
        raise ValueError(f"{calib_path}: the calibration has no robot frame")
    merged = frame is not None and all(s["flange_pose"] for s in shots.values())
    out: dict = {"scan": str(scan_dir), "mode": "robot" if merged else "camera", "shots": {}}
    for n, s in shots.items():
        valid = s["depth_mm"] > 0
        out["shots"][n] = {"depth_pct": _round(100 * valid.mean()),
                           "distance_mm": _round(np.median(s["depth_mm"][valid]))
                           if valid.any() else None}
        cv2.imwrite(str(out_dir / f"{n}.depth.jpg"), _depth_picture(s["depth_mm"]))
    kw = {"tol_mm": tol_mm, "min_height_mm": min_height_mm}
    if merged:
        up = frame["up"]
        ds = {n: DepthShot(s["depth_mm"], camera_to_table(frame, s["flange_pose"]), s["image"])
              for n, s in shots.items()}
        res = run_depth(ds, k, up=up, **kw)
        out["plate"] = _plate_numbers(res)
        _draw(res, out_dir / "plate_merged.jpg")
        plane = res.debug.get("plane")
        for n, q in ds.items():                  # where each shot alone sees table and plate
            x, y, h, _ = _heights(q, k, up)
            with np.errstate(invalid="ignore"):
                table = h[np.abs(h) <= TABLE_BAND_MM]
                top = None if plane is None else \
                    h[np.abs(h - (plane[0] * x + plane[1] * y + plane[2])) <= 2 * tol_mm]
            out["shots"][n] |= {
                "table_mm": _round(np.median(table), 2) if len(table) > 500 else None,
                "plate_mm": _round(np.median(top), 2) if top is not None and len(top) > 500
                else None}
        for key in ("table_mm", "plate_mm"):
            seen = [q[key] for q in out["shots"].values() if q[key] is not None]
            out[f"{key[:-3]}_spread_mm"] = _round(max(seen) - min(seen), 2) if seen else None
    else:
        for n, s in shots.items():
            m = table_frame(s["depth_mm"], k)
            if m is None:
                out["shots"][n]["plate"] = {"ok": False, "warnings": ["no table plane found"]}
                continue
            res = run_depth({n: DepthShot(s["depth_mm"], m, s["image"])}, k, **kw)
            out["shots"][n]["plate"] = _plate_numbers(res)
            _draw(res, out_dir / f"plate_{n}.jpg")
    (out_dir / "report.json").write_text(json.dumps(out, indent=1))
    return out


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="What the depth of a saved scan shows.")
    ap.add_argument("scan", type=Path, help="scan folder")
    ap.add_argument("--calib", type=Path, default=None,
                    help="sweep_calib.json with a robot frame: merge the shots")
    ap.add_argument("--tol-mm", type=float, default=TOL_MM)
    ap.add_argument("--min-height-mm", type=float, default=MIN_HEIGHT_MM)
    args = ap.parse_args(argv)
    try:
        out = report(args.scan, args.calib, tol_mm=args.tol_mm,
                     min_height_mm=args.min_height_mm)
    except (OSError, ValueError) as exc:
        ap.error(str(exc))
    print(json.dumps(out, indent=1))
    print(f"pictures in {args.scan / 'depth_report'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
