# Known limitations

Measured limits, so that nobody has to find them again. The limits of the depth scan are in
[depth-scan.md](depth-scan.md) section 3, those of the path planner in
[robot-design.md](robot-design.md) section 9.

## The robot route

- **A failed scan stops the program.** The operator has to start again from the first question.
- **Scan poses are chosen by hand.** Too few, or badly placed, and a plate is refused or gets false
  holes. This is what went wrong with two of the plates on the real cell.
- **Glossy plates** mirror the lamps. With the lamps off and wider settings a glossy white plate was
  measured once; later that day, from other poses, it was not.
- **Plates longer than the arm's reach** from one track position are refused at the path check.
- **Sanding is not even yet.** On a U-shaped plate about 80 % of the surface gets an amount within 25 %
  of the usual one (calculated, not measured), and corners get 1.5 to 2 times as much.
- **The track speed** at 100 % (215 mm/s) is an estimate, not a timing.
- **A spinning landing and lift-off** (`--spin-land --spin-lift`) ran in the simulator only.
- **The simulator tests were not all run again** after the last change to the path
  ([robot-program.md](robot-program.md) section 7).
- `scripts/ursim_b1.py` compares the logged path with the plan in one go and can use several GB of
  memory on a long run.

The numbered sections below are about the photo tools, except 8, which holds for every export.

## 1. Holes far from the reference marker under strong perspective
Outline accuracy stays within ±1 mm across rotation, perspective ≤0.20, noise, and
plate size. **Hole-position accuracy, however, degrades for holes located far from the
reference fiducial under strong perspective**: measured up to ~2.76 mm centroid error
at perspective 0.15 for a hole near the plate edge (vs the R4.1 ±0.5 mm target).
Centered / near-marker holes stay <0.22 mm.

**Mitigation / path:** markers spanning the plate (a known multi-marker board) and/or
per-region local homography; this is the same conclusion as Phase 3 (a single small
fiducial is insufficient). Phase 6 (below) addresses it.

**Status (Phase 6b): mitigated, not solved.** Printed sheets (`make-markers --sheets N`,
`--board boards.json`) placed around or on the plate are solved for jointly. Measured
on synthetic scenes (260 x 170 mm plate, 0.5 mm/px, 50 mm markers):

- Test scene (`tests/test_multisheet.py`, perspective 0.15, hole 15 mm from the far
  corner), hole centroid / outline max error: single marker 6.53 / 6.40 mm, one sheet in
  a corner 2.80 / 3.80 mm, 3 sheets 0.37 / 0.81 mm, 4 sheets 0.35 / 0.78 mm.
- 20 varied scenes (perspective 0.05 to 0.20, sheet rotations up to +-20 deg, image noise
  0 or 1.5): the worst hole error of the 3- and 4-sheet layouts per scene ranges from
  0.30 to 0.99 mm (median 0.51 mm, 10 of 20 above the R4.1 0.5 mm), outline up to
  1.08 mm (1 of 20 above 1 mm), all with `ok=True`. 4 sheets are no better than 3, and
  in 3 of 20 scenes one sheet beat 3 or 4. Single marker: 4 to 46 mm.
- With the true layout of all markers known, the same scenes give at most 0.26 mm, so
  the gap is estimating the sheet placements from one view: the perspective is only
  seen through each sheet's foreshortening, and the ArUco corner error on rotated
  markers (0.36 to 0.46 px rms, including an orientation bias of 0.1 to 0.4 deg) is
  amplified over the plate. The residual does not show this.
- Stand-in for the printed set (`data/sheets/boards.json`, 0.75 mm/px, perspective 0.12):
  3 sheets lying on the table around a 480 x 260 mm plate give 2.2 to 2.5 mm; 3 sheets
  lying on a 560 x 300 mm plate give up to 0.9 mm outline and 0.6 mm hole error.

Expect sub-mm results only with sheets spread over (or right around) the plate and the
camera close to straight down.

Robustness on clean synthetic scenes (2 to 4 sheets, rotations of any angle, one sheet
often clipped by the image edge, perspective 0 to 0.2, noise 0 or 1.5; 300 scenes per
scale): no sheet split, no good marker dropped and no false misprint at 0.5, 0.75, 1.0
and 1.25 mm/px. The multi-sheet residual gate is scale-aware (reject above max(1.0 mm,
1.5 px), warn above max(0.5 mm, 0.75 px), at the reference marker): the fixed 1.0 mm gate
was under 1 px with 40 px markers and rejected 11 of 300 clean scenes at 1.25 mm/px; now
0 of 300.

Two remaining limits, both measured on synthetic scenes:

- **Holes next to a marker lying on the plate.** The footprint of every detected marker
  on the plate is filled in as solid plate (so the black modules are not carved out),
  enlarged to cover its quiet zone. A hole within a few mm of such a marker can lose
  part of its edge to that fill (2 to 3 of 300 holes in the sheets-on-plate
  measurements, boundary errors up to about 10 mm). Keep sheets at least ~15 mm clear of
  holes.
- **Reference sheet seen through one damaged marker.** The frame axes come from the
  reference sheet; when it is seen through a single marker, a damaged reading of that
  marker (e.g. partly covered by another sheet) has no sheet-mate to be checked against
  and can shift the whole frame (3.4 to 3.7 mm in one synthetic scene with overlapping
  sheets). The calibration warns "Reference sheet N is seen through one marker only";
  show more of that sheet.

## 2. Single-marker calibration cannot self-detect a wrong scale
With one marker and no known layout, the metric scale rests entirely on the supplied
`marker_length_mm`; an incorrect value (or single-marker perspective error) is **not**
visible in `residual_mm` (4 corners fit their own 4 targets exactly). The pipeline now
**warns** on single-marker calibration and **rejects** (`ok=False`) when a multi-marker
`residual_mm` exceeds `max_residual_mm` (default 1.0 mm), but it cannot catch a wrong
physical marker size from one marker. Use a known multi-marker layout for trustworthy
output.

Multi-sheet calibration (Phase 6b) measures each sheet against the others, but from a
single view a size error can be absorbed as perspective. A single misprinted sheet is
detected only in well-spread layouts with 3 or more sheets. Measured on synthetic single
views at 0.75 mm/px (40 random layouts each), sheet at 97% / at 99%:

| Sheets in view | 97% caught | 99% caught |
|---|---|---|
| 2 | 0 of 40 (always warned) | 0 of 40 (always warned) |
| 3 | 24 of 40 (13 missed without a warning) | 1 of 40 |
| 4 | 38 of 40 | 9 of 40 |

A sheet is never wrongly named (0 of 240): when the culprit is ambiguous the disagreeing
sheets are listed instead. Every single-view calibration with fewer than 4 sheets (or
with sheets close together) warns that a misprinted sheet may go undetected and asks
for the 100 mm check on each page. If **every** sheet is printed at
the same wrong scale, or the manifest's `marker_mm` is wrong for all of them, the error
is uniform and stays undetectable. Check the 100 mm line on every printed page.

## 3. Low plate/background contrast floor
Two-shot differencing needs a real change signal. At very low contrast (≈20 BGR levels,
e.g. mid-grey plate on mid-grey surface) the change mask can be empty and the pipeline
returns no geometry (`ok=False`, with a "no change detected" warning). This is honest
degradation, not a crash; the contrast floor should be measured on real plates.

## 4. Synthetic harness default marker layout
`plate2dxf.testing.make_scene`'s *default* marker placement clamps markers to the frame
and does not rotate them, so it under-covers rotated / very large plates. Tests that
exercise those regimes pass explicit `marker_centers_mm` spanning the plate (see
`tests/test_pipeline_e2e.py::test_rotation_handled_with_spanning_markers`). The pipeline
itself handles rotation to 45° (0.3–0.6 mm); the limitation was the test harness default.

## 5. Not measured on real photos
All accuracy numbers here are against synthetic ground truth.

## 6. Bright-light / overexposure, auto-exposure not adapting (✅ fixed)
The first sunlit capture came back ~75% of pixels saturated (≥250), unusable. Two
hardware facts, confirmed on the D435, were the cause: (a) the device **persists** the
`enable_auto_exposure` flag across sessions, so once our old lock disabled it the camera
stayed at a *fixed* manual exposure (too dark indoors, blown out in sun); and (b) the
exposure option read-back is stale while AE is on, and frame metadata is unavailable on
this platform, so we couldn't read a value to lock.

**Fix (implemented in `RealSenseCamera`):** on stream start, explicitly **re-enable
auto-exposure + auto-white-balance**, warm up until they converge on the EMPTY scene,
then **disable them, which *freezes* the converged values on the sensor** (no value is
read) for the with-plate shot. Validated live: recovers from a forced AE-off/exposure-9000
state to a non-saturated, scene-adapted, frame-to-frame-consistent capture.

An **over/under-exposure guard** (`capture.exposure_fractions`, surfaced in the two-shot
sanity report and `run_pipeline` warnings) flags a frame that is largely saturated or
crushed. **Remaining limit:** full direct sun can still exceed the sensor's dynamic
range, which no exposure setting fixes, the guard then advises shading/adding light
(exposure bracketing / HDR is a possible future enhancement).

## 7. Dark, low-chroma plates are read as shadow and missed (open)
Detection works for plates that are **lighter than the work surface** or that have
**distinct chroma**; it fails for **dark, low-chroma (grey/black) plates darker than the
surface**, because the shadow-suppression step removes low-chroma luminance *drops* and a
dark matte plate is indistinguishable from a cast shadow by that rule. Measured on
synthetic plates against a mid-grey (120) surface (coverage = % of the true plate the
mask captured):

| Plate | Coverage |
|---|---|
| white (238) / light grey (180) | 95% ✅ |
| mid grey (=surface) | 0% (no contrast, see #3) |
| dark grey (60) / near-black (25) | **0%** ❌ |
| blue / red (chromatic, even dark) | 95% ✅ |

Proven to be the suppression: disabling `shadow_suppression` flips dark plates from
**0% → 95%**. This is the K1 risk made concrete, and it matters for bare metal (grey, low-chroma) and
black coated plates.

**Why not a one-line fix:** shadow suppression is there to stop a real cast shadow being
counted as plate (K6); simply disabling it reintroduces that error. The candidate fixes
and their trade-offs:
- **Depth (D435)**: the plate by its *height* (a shadow has none). Built for the robot route
  ([depth-scan.md](depth-scan.md)); the plate must then stand 30 mm or more above the table.
- **Blob-first, shadow-second (RGB)**: pick the largest changed blob first (the plate,
  lighter *or* darker), suppress shadow only in regions that aren't the main blob.
- **Operational backdrop**: a saturated **colored mat** makes all neutral (grey/black/
  white) plates contrast in chroma *and* keeps shadows chromatic so suppression still
  works; cheapest fix, no code change.
- **Controlled/diffuse lighting** so suppression can be relaxed; or an operator
  "dark-plate" toggle (the `shadow_suppression`/diff params already exist) as a stopgap.

The `View debug montage` popup shows the `shadow`, `clean` and `mask` stages where this is
visible.

## 8. Round holes come out as polygons (open; needs a decision)
Contour cleanup assumes straight-edged plates (R1.4). A round hole is straightened into
a polygon: on the sweep demo a 40 mm round hole became 11 vertices, up to 2.2 mm off
the circle (centre 0.7 mm off). Turning straightening off keeps the circle but makes
the straight outline jagged (246 vertices). Path: detect circular holes and fit a
circle (DXF CIRCLE, STEP cylinder cut), straighten the rest. Applies to single photos
and sweeps alike.

## 9. Robot sweep (Phase 6c)
- Accuracy is limited by the one-time calibration (ArUco corner accuracy): synthetic
  demo outline 0.93 mm, hole centroids up to 0.74 mm vs 0.29 / 0.22 mm with a perfect
  calibration. Not yet measured on real D435 photos.
- The thickness correction needs the plate's cut edges to look different from the
  table; otherwise edges facing the camera come out up to t x d / h too small (10 mm
  plate, 300 mm off-axis at 600 mm height: ~5 mm).
- No per-pose lighting or camera-moved check (the single-shot check reads the image
  border, which the plate covers). Re-take the empty sweep when the lighting changes.
- The calibration is only valid for the camera mount and poses it was made with.

