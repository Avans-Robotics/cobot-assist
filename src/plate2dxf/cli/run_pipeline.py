"""run_pipeline — full plate→DXF run (Phase 4).

Backends:
  * synthetic : generate a scene (rectangle/with-hole) and run end to end — no hardware.
  * file      : --empty / --plate image paths (real photos). Needs --marker-mm; uses
                single-marker calibration unless markers are absent (then warns, R2.5).

--board takes a one-board layout ({id: [[x,y]*4]} mm, from make-markers) or a
boards.json sheet manifest (make-markers --sheets): with a manifest, any of its sheets
in view are solved for jointly (multi-sheet calibration, Phase 6b).

Writes a DXF (and with --step an extruded STEP solid next to it, R3.7) and prints a
summary (confidence, residual, #holes, warnings).
"""

from __future__ import annotations

import argparse
import math
from pathlib import Path

from ..calib import SheetSet, load_board
from ..capture import Frame
from ..pipeline import run_pipeline
from ..step import DEFAULT_THICKNESS_MM, STEP_MISSING_HINT, step_available


def _synthetic_inputs():
    from ..testing import make_scene, rectangle_outline
    hole = rectangle_outline(40, 40) + [320.0, 150.0]
    scene = make_scene(plate_size_mm=(220, 150), plate_center_mm=(320, 180),
                       holes_mm=[hole], marker_length_mm=40.0, seed=0)
    return (scene.empty, scene.plate, 40.0, scene.truth.markers_mm)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run the plate→DXF pipeline.")
    parser.add_argument("--source", choices=["synthetic", "file"], default="synthetic")
    parser.add_argument("--empty", type=Path, help="empty-surface image (source=file)")
    parser.add_argument("--plate", type=Path, help="with-plate image (source=file)")
    parser.add_argument("--marker-mm", type=float, default=40.0,
                        help="ArUco marker side length in mm (source=file)")
    parser.add_argument("--dict", default="DICT_4X4_50", help="ArUco dictionary")
    parser.add_argument("--board", type=Path, default=None,
                        help="JSON multi-marker layout {id:[[x,y]*4]} in mm, or a boards.json "
                             "sheet manifest (multi-sheet), for accurate perspective-correcting "
                             "calibration (recommended over one marker)")
    parser.add_argument("--simplify", type=float, default=0.3,
                        help="contour simplification tolerance in mm (default 0.3)")
    parser.add_argument("--diff-thresh", type=int, default=None,
                        help="differencing threshold (lower = more sensitive; default 25)")
    parser.add_argument("--no-straighten", action="store_true",
                        help="disable straight-edge line fitting (keep raw RDP polygon)")
    parser.add_argument("--out", type=Path, default=Path("data/plate.dxf"))
    parser.add_argument("--step", action="store_true",
                        help="also write a STEP solid next to --out (same name, .step)")
    parser.add_argument("--thickness-mm", type=float, default=DEFAULT_THICKNESS_MM,
                        help="plate thickness in mm for the STEP solid "
                             f"(default {DEFAULT_THICKNESS_MM:g})")
    parser.add_argument("--overlay", type=Path, default=None,
                        help="also save a review overlay (detected outline/holes + "
                             "warnings) here — works even without markers, for QA")
    parser.add_argument("--debug-dir", type=Path, default=None,
                        help="dump all intermediate stages (empty_aligned, score, "
                             "changed_raw, shadow, clean, solid, mask), a montage, and "
                             "the overlay to this folder, for tuning on real plates")
    args = parser.parse_args(argv)
    if args.step:
        if not step_available():
            parser.error(STEP_MISSING_HINT)
        if not math.isfinite(args.thickness_mm) or args.thickness_mm <= 0:
            parser.error("--thickness-mm must be a finite number > 0")
        if args.out.suffix.lower() in (".step", ".stp"):
            parser.error("--out is the DXF path; the STEP is written next to it as .step")

    layout = None
    if args.source == "file":
        if not (args.empty and args.plate):
            parser.error("source=file requires --empty and --plate")
        empty = Frame.load(args.empty).image
        plate = Frame.load(args.plate).image
        marker_mm = args.marker_mm
    else:
        empty, plate, marker_mm, layout = _synthetic_inputs()

    sheets = None
    if args.board is not None:
        try:
            board = load_board(args.board)
        except (OSError, ValueError) as exc:
            parser.error(f"--board: {exc}")
        if isinstance(board, SheetSet):
            sheets, layout = board, None
            print(f"[run_pipeline] {args.board} is a sheet manifest ({len(sheets.sheets)} "
                  f"sheets, {sheets.dictionary}, {sheets.marker_mm:g} mm markers); it "
                  "overrides --dict/--marker-mm")
        else:
            layout = board

    diff_kwargs = {"diff_thresh": args.diff_thresh} if args.diff_thresh is not None else None
    result = run_pipeline(empty, plate, marker_length_mm=marker_mm,
                          dictionary=args.dict, marker_layout_mm=layout,
                          simplify_mm=args.simplify, straighten=not args.no_straighten,
                          diff_kwargs=diff_kwargs, sheet_set=sheets)

    print("--- pipeline result ---")
    print(f"  ok           : {result.ok}")
    print(f"  confidence   : {result.confidence:.3f}")
    if result.calibration is not None:
        print(f"  markers      : {result.calibration.detected_ids}")
        if result.calibration.n_sheets:
            print(f"  sheets       : {result.calibration.n_sheets}")
        print(f"  residual_mm  : {result.calibration.residual_mm:.3f}")
        print(f"  mm/px        : {result.calibration.mm_per_px:.4f}")
    n_out_mm = 0 if result.outline_mm is None else len(result.outline_mm)
    n_out_px = 0 if result.outline_px is None else len(result.outline_px)
    print(f"  outline pts  : {n_out_mm} mm / {n_out_px} px   "
          f"holes: {len(result.holes_mm)} mm / {len(result.holes_px)} px")
    print(f"  edge residual: {result.edge_residual_px:.2f} px (straightness)")
    for warn in result.warnings:
        print(f"  ! {warn}")

    if args.overlay is not None:
        import cv2

        from ..review import draw_overlay
        args.overlay.parent.mkdir(parents=True, exist_ok=True)
        cv2.imwrite(str(args.overlay), draw_overlay(plate, result))
        print(f"[run_pipeline] wrote overlay -> {args.overlay}")

    if args.debug_dir is not None:
        from ..review import save_debug
        save_debug(result, args.debug_dir, source_image=plate)
        print(f"[run_pipeline] wrote debug stages + montage -> {args.debug_dir}/")

    if result.ok:
        if args.step:  # STEP first: if the solid is rejected, no half-finished job is left
            try:
                step = result.export_step(args.out.with_suffix(".step"), args.thickness_mm)
            except (RuntimeError, ValueError) as exc:
                print(f"[run_pipeline] STEP export failed, nothing written: {exc}")
                return 1
            print(f"[run_pipeline] wrote STEP ({args.thickness_mm:g} mm thick) -> {step}")
        path = result.export_dxf(args.out)
        print(f"[run_pipeline] wrote DXF -> {path}")
        return 0
    print("[run_pipeline] no metric geometry; DXF/STEP not written.")
    return 1


if __name__ == "__main__":  # pragma: no cover
    raise SystemExit(main())
