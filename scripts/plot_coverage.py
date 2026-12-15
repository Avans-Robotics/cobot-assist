#!/usr/bin/env python3
"""Plot sanding coverage paths (path + sanding-amount heat map) for review.

    python scripts/plot_coverage.py --scan data/cell/scans/<plate scan> \\
        --calib data/cell/scans/sweep_calib.json --out data/coverage_review
    python scripts/plot_coverage.py --examples --out data/coverage_review

A scan is processed again from its depth shots (as the scan server does with --method depth);
the path is drawn over its photo mosaic.
"""

import argparse
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import cv2  # noqa: E402
import matplotlib.pyplot as plt  # noqa: E402
import numpy as np  # noqa: E402
from matplotlib.lines import Line2D  # noqa: E402

from plate2dxf.cobot.coverage import (  # noqa: E402
    LINK_FORCE,
    LINK_SPEED,
    SandParams,
    hole_size_mm,
    plan_coverage,
    sanding_map,
)
from plate2dxf.testing.plates import EXAMPLES  # noqa: E402

# categorical order, fixed (dataviz reference palette); sections past 7 are grey
SECTION_COLORS = ["#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac", "#008a17", "#6a4ce2"]
SPEED_MM_S = 100.0


def _tf(m, pts):
    q = np.asarray(pts, float).reshape(-1, 1, 2)
    return cv2.perspectiveTransform(q, m).reshape(-1, 2)


def render(path, title, outline, holes, params, background=None, mm_to_px=None):
    """PNG: path over the background (left), sanding amount (right), numbers below."""
    plan = plan_coverage(outline, holes, params)
    smap = sanding_map(plan, outline, holes, params)
    if background is None:                         # plain canvas, 1 px per mm
        lo = outline.min(0) - 150
        mm_to_px = np.array([[1, 0, -lo[0]], [0, 1, -lo[1]], [0, 0, 1]], float)
        w, h = np.ceil(outline.max(0) + 150 - lo).astype(int)
        background = np.full((h, w, 3), 245, np.uint8)
    m = np.asarray(mm_to_px, float)
    h, w = background.shape[:2]
    g = smap.grid
    grid_to_mm = np.array([[g.res, 0, g.origin[0]], [0, g.res, g.origin[1]], [0, 0, 1]])
    warp = m @ grid_to_mm
    amount = cv2.warpPerspective(smap.amount.astype(np.float32), warp, (w, h),
                                 flags=cv2.INTER_LINEAR)
    mat = cv2.warpPerspective(smap.material.astype(np.uint8), warp, (w, h),
                              flags=cv2.INTER_NEAREST) > 0
    o = _tf(m, outline)
    span = np.ptp(o, axis=0).max()
    pad = 0.12 * span
    x0, y0 = o.min(0) - pad
    x1, y1 = o.max(0) + pad
    aspect = (y1 - y0) / (x1 - x0)
    fig, axs = plt.subplots(1, 2, figsize=(16, 16 / 2 * aspect + 1.6), dpi=110)
    rgb = background[..., ::-1]
    gray = cv2.cvtColor(background, cv2.COLOR_BGR2GRAY)
    axs[0].imshow(rgb)
    axs[1].imshow(gray, cmap="gray", vmin=-200, vmax=400)   # dimmed photo under the heat map
    im = axs[1].imshow(np.ma.masked_where(~mat, amount), cmap="RdBu_r", vmin=0, vmax=2,
                       interpolation="nearest")
    for ax in axs:
        ax.plot(*np.vstack([o, o[:1]]).T, color="#191919", lw=1.4)
        for hole in holes:
            q = _tf(m, hole)
            small = hole_size_mm(hole) < params.min_hole_mm
            ax.plot(*np.vstack([q, q[:1]]).T, color="#191919", lw=1.0,
                    ls=":" if small else "-")
        ax.set_xlim(x0, x1)
        ax.set_ylim(y1, y0)
        ax.set_xticks([])
        ax.set_yticks([])
    for s in plan.segments:
        q = _tf(m, s.pts)
        if s.kind in ("sand", "edge"):
            col = SECTION_COLORS[s.piece] if s.piece < len(SECTION_COLORS) else "#9c9c9c"
            axs[0].plot(*q.T, color=col, lw=1.6, solid_capstyle="round")
            d = np.r_[0, np.cumsum(np.linalg.norm(np.diff(s.pts, axis=0), axis=1))]
            tip = _tf(m, [np.interp(min(40.0, d[-1]), d, s.pts[:, k]) for k in (0, 1)])[0]
            axs[0].annotate("", xy=tip, xytext=q[0],              # 40 mm along the path
                            arrowprops=dict(arrowstyle="-|>", color=col, lw=1.6))
            axs[0].text(*q[0], f" {s.piece + 1}", color="#191919", fontsize=9,
                        va="bottom", bbox=dict(fc="white", ec="none", alpha=0.8, pad=0.5))
        else:
            axs[0].plot(*q.T, color="#191919", lw=1.6, ls="--" if s.kind == "link" else ":")
    if plan.segments:
        axs[0].plot(*_tf(m, plan.segments[0].pts[:1])[0], "o", ms=11, mfc="none",
                    mec="#191919", mew=2)
    axs[0].legend(handles=[
        Line2D([], [], color=SECTION_COLORS[0], lw=1.6,
               label="sanding: edge pass or zigzag (colour, number = run order)"),
        Line2D([], [], color="#191919", lw=1.6, ls="--",
               label=f"link: pad down, {LINK_SPEED:g}x speed, {LINK_FORCE:g}x force"
               if (LINK_SPEED, LINK_FORCE) != (1, 1) else "link: pad down, sanding as usual"),
        Line2D([], [], color="#191919", lw=1.6, ls=":", label="lift"),
        Line2D([], [], color="#191919", marker="o", ls="", mfc="none", label="start")],
        loc="lower left", fontsize=8, framealpha=0.9)
    axs[0].set_title("path", fontsize=11, loc="left")
    axs[1].set_title("sanding amount (1 = typical; blue less, red more)", fontsize=11,
                     loc="left")
    fig.colorbar(im, ax=axs[1], fraction=0.035, pad=0.02, ticks=[0, 0.5, 1, 1.5, 2])
    sand = plan.length_mm("sand") + plan.length_mm("edge")
    link = plan.length_mm("link")
    minutes = (sand / SPEED_MM_S + link / (LINK_SPEED * SPEED_MM_S)) / 60
    across = abs(np.sin(np.radians(plan.angle_deg))) >= np.sin(np.radians(45))
    text = (f"{title}   rows {'across the track (y)' if across else 'along the track (x)'} "
            f"at {plan.angle_deg:.1f} deg, {plan.n_edges} edge pass(es), "
            f"{plan.n_sections} zigzag section(s), {plan.n_lifts} lift(s)\n"
            f"sanding path {sand / 1000:.1f} m, links {link / 1000:.2f} m, "
            f"{minutes:.1f} min at {SPEED_MM_S:g} mm/s   |   covered {smap.coverage:.1%}, "
            f"within +-25 % of typical {smap.uniform:.0%}, 95th percentile {smap.p95:.2f}x"
            + (f"\nWARNING {'; '.join(plan.warnings)}" if plan.warnings else ""))
    fig.text(0.01, 0.01, text, fontsize=10, va="bottom", family="monospace")
    fig.tight_layout(rect=(0, 0.08, 1, 1))
    fig.savefig(path)
    plt.close(fig)
    print(f"{path}\n  {text}")
    return plan, smap


def _scan(scan_dir: Path, calib: Path, params: SandParams):
    """Outline, holes (planning frame), mosaic and planning-mm -> mosaic-px of a depth scan."""
    from plate2dxf.cobot.handeye import plan_frame
    from plate2dxf.cobot.server import ScanService, _logged

    intr = json.loads((scan_dir / "intrinsics.json").read_text())
    k = np.array([[intr["fx"], 0, intr["ppx"]], [0, intr["fy"], intr["ppy"]], [0, 0, 1.0]])

    class _Cam:                                    # only the intrinsics are read
        def intrinsics(self):
            return k, (intr["width"], intr["height"])

    # settings for a glossy plate (docs/depth-scan.md): the defaults reject one
    svc = ScanService(scan_dir / "review_tmp", camera=_Cam(), calib_path=calib, method="depth",
                      depth_tol_mm=8.0, max_depth_mm=1400.0, max_disagree=0.2)
    got = {}
    svc._finish = lambda _d, res, *a, **kw: got.update(res=res) or "OK"
    reply = svc._plate_depth(scan_dir, _logged(scan_dir), 10.0, params)
    if "res" not in got:
        raise SystemExit(f"scan not processed: {reply}")
    res = got["res"]
    turn = plan_frame(svc.calib.robot)[:2, :2]
    back = np.eye(3)
    back[:2, :2] = turn.T                          # planning frame -> W -> mosaic pixels
    return (res.outline_mm @ turn.T, [h @ turn.T for h in res.holes_mm], res.debug["mosaic"],
            res.calibration.mm_to_image @ back)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--scan", type=Path, help="plate scan folder (depth shots)")
    ap.add_argument("--calib", type=Path, help="sweep_calib.json for --scan")
    ap.add_argument("--examples", action="store_true", help="the example plates")
    ap.add_argument("--out", type=Path, default=Path("."))
    ap.add_argument("--min-hole", type=float, default=50.0, help="min_hole_mm")
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    params = SandParams(min_hole_mm=a.min_hole)
    if a.scan:
        outline, holes, mosaic, m = _scan(a.scan, a.calib, params)
        render(a.out / f"coverage_{a.scan.name}.png", a.scan.name, outline, holes, params,
               mosaic, m)
    if a.examples:
        for name, (outline, holes) in EXAMPLES.items():
            render(a.out / f"coverage_{name}.png", name, outline, holes, params)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
