"""make_markers — generate a print-ready ArUco board + matching ``--board`` layout.

Why this exists
---------------
The pipeline's metric scale comes entirely from the printed marker's *physical*
size (``--marker-mm``) and, for perspective-correcting calibration, from a *known*
multi-marker layout (``--board``; see :mod:`plate2dxf.calib.aruco`). Eyeballing a
printout invites two silent errors: printing at the wrong scale, and guessing the
marker positions. This tool removes both:

  * renders the markers at an **exact** physical size onto an A4 (or custom) sheet,
    with a 100 mm "measure-me" ruler so the operator can confirm print scale with
    any ruler — no calipers needed;
  * emits the **exact** ``board.json`` layout (``{id: [[x,y]*4]}`` mm corners,
    TL,TR,BR,BL, y-down — the schema :func:`plate2dxf.cli.run_pipeline._load_board`
    reads) so the printed sheet can be used directly with ``--board``.

Use the printed sheet as a small **rigid board laid flat on a solid area of the
plate** (coplanar with the traced surface): accurate *and* parallax-free. If you
instead cut the markers apart and place them individually, the fixed layout no
longer holds — drop ``--board`` and fall back to single-marker calibration.

Default dictionary ``DICT_4X4_50`` matches the pipeline; default marker size is
50 mm — pass the same value to ``plate2dxf-run`` via ``--marker-mm``. Traceability:
R2.2 (fiducials of known size), R1.3/R3.5 (scale + origin).

``--sheets N`` prints N sheets (one per page) with disjoint id ranges (sheet i holds
ids 4i..4i+3) and writes the ``boards.json`` sheet manifest
(:mod:`plate2dxf.calib.sheets`) for multi-sheet and sweep calibration (Phase 6).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from ..calib.sheets import SheetSet, save_sheet_manifest

IDS_PER_SHEET = 4  # 2x2 grid; fits A4 at the default 50 mm marker size

# Corner order used everywhere in the project: TL, TR, BR, BL in a y-down mm frame
# (matches plate2dxf.calib.aruco._centered_corners and testing.synthetic).


def aruco_dictionary(name: str):
    """Return the predefined ArUco dictionary object, or raise a clear error."""
    const = getattr(cv2.aruco, name, None)
    if const is None:
        raise ValueError(f"Unknown ArUco dictionary: {name!r}")
    return cv2.aruco.getPredefinedDictionary(const)


def marker_square(dictionary_name: str, marker_id: int, side_px: int,
                  *, border_bits: int = 1) -> np.ndarray:
    """The marker's black square (no outer quiet zone) as a uint8 grayscale image.

    ``side_px`` is the side of the black square — i.e. what ``marker_length_mm``
    refers to physically (the black border is part of the ArUco pattern, not a
    quiet zone). Detection corners land on this square's outer corners.
    """
    d = aruco_dictionary(dictionary_name)
    return cv2.aruco.generateImageMarker(d, int(marker_id), int(side_px),
                                         borderBits=border_bits)


def marker_with_quiet_zone(square: np.ndarray, quiet_px: int) -> np.ndarray:
    """White quiet-zone border around a marker square (needed for a cut-out marker)."""
    return cv2.copyMakeBorder(square, quiet_px, quiet_px, quiet_px, quiet_px,
                              cv2.BORDER_CONSTANT, value=255)


def _corners_from_center(cx: float, cy: float, marker_mm: float) -> np.ndarray:
    h = marker_mm / 2.0
    return np.array([[cx - h, cy - h], [cx + h, cy - h],
                     [cx + h, cy + h], [cx - h, cy + h]], dtype=np.float64)


def grid_centers(ids: list[int], marker_mm: float, cols: int, gap_mm: float,
                 *, origin: tuple[float, float] = (0.0, 0.0)) -> dict[int, tuple[float, float]]:
    """Centre (mm) of each marker laid out left-to-right, top-to-bottom in a grid.

    ``origin`` is the top-left corner of the first marker's black square.
    """
    step = marker_mm + gap_mm
    half = marker_mm / 2.0
    ox, oy = origin
    centers: dict[int, tuple[float, float]] = {}
    for i, mid in enumerate(ids):
        r, c = divmod(i, cols)
        centers[int(mid)] = (ox + c * step + half, oy + r * step + half)
    return centers


def board_layout(ids: list[int], marker_mm: float, cols: int,
                 gap_mm: float) -> dict[int, np.ndarray]:
    """Marker-corner layout (mm) for ``--board``: id -> (4,2) TL,TR,BR,BL, y-down.

    Frame origin is the top-left corner of the grid (marker 0's black square).
    """
    centers = grid_centers(ids, marker_mm, cols, gap_mm)
    return {mid: _corners_from_center(cx, cy, marker_mm) for mid, (cx, cy) in centers.items()}


def save_board_json(path: Path, layout: dict[int, np.ndarray]) -> Path:
    """Write the layout as ``{id: [[x,y]*4]}`` — the schema ``--board`` reads."""
    data = {str(mid): np.asarray(c, dtype=float).tolist() for mid, c in layout.items()}
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(data, indent=2))
    return path


def save_marker_pngs(out_dir: Path, ids: list[int], dictionary_name: str,
                     side_px: int, *, quiet_modules: float = 2.0,
                     border_bits: int = 1) -> list[Path]:
    """Write one PNG per marker (with a white quiet zone) for cut-out / reference use."""
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    d = aruco_dictionary(dictionary_name)
    total_modules = d.markerSize + 2 * border_bits  # data + black border
    quiet_px = max(1, int(round(side_px / total_modules * quiet_modules)))
    paths: list[Path] = []
    for mid in ids:
        img = marker_with_quiet_zone(marker_square(dictionary_name, mid, side_px,
                                                   border_bits=border_bits), quiet_px)
        p = out_dir / f"marker_{mid}.png"
        cv2.imwrite(str(p), img)
        paths.append(p)
    return paths


def _pyplot():
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except ImportError as e:  # pragma: no cover - exercised only without the extra
        raise RuntimeError(
            "render_sheet needs matplotlib — install it with: pip install -e \".[markers]\""
        ) from e
    return plt


def render_sheet(path: Path, ids: list[int], marker_mm: float, *, cols: int = 2,
                 gap_mm: float = 30.0, dictionary_name: str = "DICT_4X4_50",
                 page_mm: tuple[float, float] = (210.0, 297.0),
                 margin_mm: float = 15.0, side_px: int | None = None) -> Path:
    """Render the markers at exact physical size to a printable sheet (.pdf or .png).

    Markers are placed at their :func:`board_layout` relative positions, centred
    horizontally, each labelled with its id + size, plus a 100 mm scale-check line.
    Requires matplotlib (``pip install -e ".[markers]"``). Format is taken from the
    file extension.
    """
    plt = _pyplot()
    fig = _sheet_figure(plt, ids, marker_mm, cols=cols, gap_mm=gap_mm,
                        dictionary_name=dictionary_name, page_mm=page_mm,
                        margin_mm=margin_mm, side_px=side_px)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(str(path))
    plt.close(fig)
    return path


def render_sheets(path: Path, sheets: list[list[int]], marker_mm: float, *,
                  cols: int = 2, gap_mm: float = 30.0, dictionary_name: str = "DICT_4X4_50",
                  page_mm: tuple[float, float] = (210.0, 297.0),
                  margin_mm: float = 15.0, side_px: int | None = None) -> Path:
    """Render several sheets into one multi-page PDF, one sheet per page (Phase 6a)."""
    plt = _pyplot()
    from matplotlib.backends.backend_pdf import PdfPages

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(str(path)) as pdf:
        for i, ids in enumerate(sheets):
            fig = _sheet_figure(plt, ids, marker_mm, cols=cols, gap_mm=gap_mm,
                                dictionary_name=dictionary_name, page_mm=page_mm,
                                margin_mm=margin_mm, side_px=side_px,
                                label=f"Sheet {i} (ids {ids[0]}-{ids[-1]})")
            pdf.savefig(fig)
            plt.close(fig)
    return path


def _sheet_figure(plt, ids: list[int], marker_mm: float, *, cols: int, gap_mm: float,
                  dictionary_name: str, page_mm: tuple[float, float], margin_mm: float,
                  side_px: int | None, label: str | None = None):
    page_w, page_h = page_mm
    rows = (len(ids) + cols - 1) // cols
    grid_w = cols * marker_mm + (cols - 1) * gap_mm
    grid_h = rows * marker_mm + (rows - 1) * gap_mm
    start_x = max(margin_mm, (page_w - grid_w) / 2.0)
    start_y = margin_mm + 10.0  # leave room for the title strip
    if start_y + grid_h > page_h - margin_mm - 12.0:
        raise ValueError(
            f"Grid ({grid_w:.0f}x{grid_h:.0f} mm) does not fit on the "
            f"{page_w:.0f}x{page_h:.0f} mm page; reduce --gap-mm/--marker-mm or --cols."
        )
    if side_px is None:
        d = aruco_dictionary(dictionary_name)
        total = d.markerSize + 2  # render ~80 px per module → ~crisp at any print size
        side_px = total * 80

    centers = grid_centers(ids, marker_mm, cols, gap_mm, origin=(start_x, start_y))
    half = marker_mm / 2.0

    mm_per_in = 25.4
    fig = plt.figure(figsize=(page_w / mm_per_in, page_h / mm_per_in))
    ax = fig.add_axes((0, 0, 1, 1))
    ax.set_xlim(0, page_w)
    ax.set_ylim(page_h, 0)  # y-down, mm
    ax.axis("off")

    title = "plate2dxf ArUco markers — PRINT AT 100% (Actual size). Do NOT 'Fit to page'."
    if label:
        title = f"{label} · {title}"
    ax.text(page_w / 2, margin_mm / 2, title, ha="center", va="center", fontsize=8,
            weight="bold")

    for mid, (cx, cy) in centers.items():
        x0, y0 = cx - half, cy - half
        img = marker_square(dictionary_name, mid, side_px)
        ax.imshow(img, cmap="gray", vmin=0, vmax=255, interpolation="nearest",
                  origin="upper", extent=(x0, x0 + marker_mm, y0 + marker_mm, y0), zorder=2)
        ax.text(cx, y0 + marker_mm + 2.5, f"ID {mid}  ·  {marker_mm:g} mm",
                ha="center", va="top", fontsize=7)

    # 100 mm scale-check ruler near the bottom margin
    ry = page_h - margin_mm
    rx0 = start_x
    ax.plot([rx0, rx0 + 100], [ry, ry], color="black", lw=1.0)
    for tx in (rx0, rx0 + 100):
        ax.plot([tx, tx], [ry - 2.5, ry + 2.5], color="black", lw=1.0)
    ax.text(rx0 + 50, ry - 3.5,
            "100 mm — measure this line; if it isn't 100 mm your print scale is wrong",
            ha="center", va="bottom", fontsize=7)
    return fig


def sheet_set(n_sheets: int, marker_mm: float, cols: int, gap_mm: float,
              dictionary_name: str) -> SheetSet:
    """N sheets with disjoint id ranges (sheet i: ids 4i..4i+3), each in its own frame."""
    capacity = aruco_dictionary(dictionary_name).bytesList.shape[0]
    if n_sheets < 1 or n_sheets * IDS_PER_SHEET > capacity:
        raise ValueError(
            f"{n_sheets} sheets need {n_sheets * IDS_PER_SHEET} ids but {dictionary_name} "
            f"holds {capacity}; use a larger dictionary (e.g. DICT_4X4_250).")
    sheets = {
        s: board_layout(list(range(s * IDS_PER_SHEET, (s + 1) * IDS_PER_SHEET)),
                        marker_mm, cols, gap_mm)
        for s in range(n_sheets)
    }
    return SheetSet(dictionary=dictionary_name, marker_mm=marker_mm, sheets=sheets)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Generate a print-ready ArUco marker board + --board layout JSON.")
    parser.add_argument("--ids", type=int, nargs="+", default=[0, 1, 2, 3],
                        help="marker ids to emit (default: 0 1 2 3)")
    parser.add_argument("--marker-mm", type=float, default=50.0,
                        help="physical side of each marker's black square, mm (default 50). "
                             "Pass the same value to plate2dxf-run via --marker-mm.")
    parser.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary")
    parser.add_argument("--cols", type=int, default=2, help="grid columns (default 2)")
    parser.add_argument("--gap-mm", type=float, default=30.0,
                        help="white gap between markers, mm — also the quiet zone (default 30)")
    parser.add_argument("--page", choices=["A4", "A3", "Letter"], default="A4")
    parser.add_argument("--margin-mm", type=float, default=15.0)
    parser.add_argument("--out-dir", type=Path, default=Path("data/markers"))
    parser.add_argument("--no-pdf", action="store_true",
                        help="skip the printable sheet (PNGs + board.json only)")
    parser.add_argument("--sheets", type=int, default=None,
                        help="print N sheets with disjoint ids (4 per sheet) and write the "
                             "boards.json manifest for multi-sheet / sweep calibration")
    args = parser.parse_args(argv)
    if args.sheets is not None:
        return _main_sheets(args)

    pages = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "Letter": (215.9, 279.4)}
    page_mm = pages[args.page]
    ids = [int(i) for i in args.ids]
    out_dir = Path(args.out_dir)

    # board layout JSON (relative geometry — independent of page margins)
    layout = board_layout(ids, args.marker_mm, args.cols, args.gap_mm)
    board_path = save_board_json(out_dir / "board.json", layout)

    # individual PNGs (cut-out / synthetic-test use)
    d = aruco_dictionary(args.dict)
    side_px = (d.markerSize + 2) * 80
    png_paths = save_marker_pngs(out_dir, ids, args.dict, side_px)

    pdf_path = None
    if not args.no_pdf:
        try:
            pdf_path = render_sheet(out_dir / "markers.pdf", ids, args.marker_mm,
                                    cols=args.cols, gap_mm=args.gap_mm,
                                    dictionary_name=args.dict, page_mm=page_mm,
                                    margin_mm=args.margin_mm, side_px=side_px)
        except RuntimeError as e:
            print(f"[make_markers] {e}")
            print("[make_markers] continuing without the PDF (PNGs + board.json written).")

    print("--- make_markers ---")
    print(f"  dictionary : {args.dict}   ids: {ids}")
    print(f"  marker size: {args.marker_mm:g} mm   grid: {args.cols} cols, gap {args.gap_mm:g} mm")
    if pdf_path is not None:
        print(f"  sheet      : {pdf_path}   (print at 100% on {args.page}; verify the 100 mm line)")
    print(f"  board JSON : {board_path}")
    print(f"  next       : plate2dxf-run --source file --empty E.png --plate P.png "
          f"--marker-mm {args.marker_mm:g} --board {board_path}")
    print(f"  PNGs       : {len(png_paths)} files in {out_dir}/")
    print("  placement  : lay the printed sheet flat on a SOLID area of the plate "
          "(coplanar, clear of edges/holes), keep all markers visible in the with-plate shot.")
    return 0


def _main_sheets(args) -> int:
    pages = {"A4": (210.0, 297.0), "A3": (297.0, 420.0), "Letter": (215.9, 279.4)}
    out_dir = Path(args.out_dir)
    try:
        sset = sheet_set(args.sheets, args.marker_mm, args.cols, args.gap_mm, args.dict)
    except ValueError as e:
        print(f"[make_markers] {e}")
        return 2
    manifest = save_sheet_manifest(out_dir / "boards.json", sset)
    all_ids = [m for layout in sset.sheets.values() for m in layout]
    d = aruco_dictionary(args.dict)
    side_px = (d.markerSize + 2) * 80
    save_marker_pngs(out_dir, all_ids, args.dict, side_px)

    pdf_path = None
    if not args.no_pdf:
        try:
            pdf_path = render_sheets(out_dir / "sheets.pdf",
                                     [sorted(layout) for layout in sset.sheets.values()],
                                     args.marker_mm, cols=args.cols, gap_mm=args.gap_mm,
                                     dictionary_name=args.dict, page_mm=pages[args.page],
                                     margin_mm=args.margin_mm, side_px=side_px)
        except (RuntimeError, ValueError) as e:
            print(f"[make_markers] {e}")
            print("[make_markers] continuing without the PDF (PNGs + boards.json written).")

    print("--- make_markers (sheets) ---")
    print(f"  dictionary : {args.dict}   sheets: {args.sheets}   ids: 0-{max(all_ids)}")
    print(f"  marker size: {args.marker_mm:g} mm")
    if pdf_path is not None:
        print(f"  sheets     : {pdf_path}   (one sheet per page; print at 100% on "
              f"{args.page}; verify the 100 mm line on every page)")
    print(f"  manifest   : {manifest}")
    print("  placement  : each camera view must see at least one complete sheet, and "
          "neighbouring views must share a sheet (docs/sweep-design.md).")
    return 0


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
