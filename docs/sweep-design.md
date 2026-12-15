# Sweep design: several photos, one plate

How `plate2dxf-sweep` stitches photo pairs of a plate that does not fit in one photo, and how
several marker sheets are solved together. The marker solver (sections 2 to 4) is also what the
robot route uses for its calibration. For a plate on a robot, use the depth scan
([depth-scan.md](depth-scan.md)): it needs no photos of the empty table.

## 1. How it works

The camera visits the same fixed poses every time. A robot repeats a pose to 0.05 mm, so a
mapping from image to table that is measured once per pose stays valid until the camera mount or
the poses change. No markers are needed on the plate.

| When | What |
|---|---|
| Once | marker sheets on the empty table, one photo per pose: the mapping of every pose, in mm |
| Start of a session, or new light | one photo per pose of the empty table |
| Per plate | one photo per pose with the plate: each pose gives a mask, the masks are merged |

**Where to lay the sheets.** Every pose sees at least two complete sheets, one of them near the
middle of the view, and neighbouring poses share a sheet. For 2 x 2 poses that is 8 sheets: one
in each overlap and one in the middle of each view. With only the 4 sheets in the overlaps the
mapping was off by up to 1.6 mm in the middle of a view, while the residual said 0.22 mm.

## 2. Frames

- **Table frame W**: mm on the table (z = 0), x right, y down, as in an image. Origin at the
  reference sheet's lowest marker (R3.5). The DXF and STEP writers turn y up.
- **Sheet placement**: a turn and a shift per sheet into W. The reference sheet has none.
- **Pose mapping**: image pixels of a pose to mm in W, for the plane the sheets lay on.

## 3. Sheet manifest

Each printed sheet carries a disjoint id range; ArUco detection is keyed by id, so
duplicate ids would silently collide. `plate2dxf-make-markers --sheets N` prints N sheets
(one per page) and writes `boards.json`:

```json
{
  "dictionary": "DICT_4X4_50",
  "marker_mm": 50.0,
  "sheets": {
    "0": {"ids": [0, 1, 2, 3], "layout": {"0": [[0,0],[50,0],[50,50],[0,50]], "...": []}},
    "1": {"ids": [4, 5, 6, 7], "layout": {"...": []}}
  }
}
```

`DICT_4X4_50` holds 12 sheets of 4; more sheets need `DICT_4X4_100`/`_250`. The existing
single-sheet `board.json` stays valid for single-photo jobs.

## 4. Joint solver (`calib/solver.py`)

One solver serves one image with several sheets, and many poses with several sheets.

Unknowns: `H_k` per image (8 dof) and `T_b` per non-reference sheet (3 dof).
Observations: detected marker corners `p` (px) of marker m on sheet b in image k, with
known sheet-local corner `q`. Residual in mm on the plane:

```
r = H_k(p) - T_b(q)
```

1. **Check each sheet in each image**: each marker is predicted from a homography of its
   sheet-mates (leave one out); the worst one is dropped while it misses by more than
   3 px and at least 4 markers remain. Three inconsistent markers, or no strict majority,
   mean the sheet is not used in that image (thresholds in pixels because corner noise
   is; clean scenes at 0.5 to 1.25 mm/px never trigger it).
2. **Initialise** from the best-seen (image, sheet) pair, which is the internal gauge,
   and grow along the strongest image-sheet links (homography from a placed sheet, 2D
   Procrustes for a newly seen sheet), then alternate a few homography / placement passes.
   A disconnected graph is an error naming the unreachable poses. The result is
   re-expressed in frame W at the end, so a barely seen reference sheet cannot spoil it.
3. **Refine** all parameters jointly with `scipy.optimize.least_squares`, residuals
   weighted to pixels, Huber loss (a wide scale first, then 1 px); markers still more than
   2.5 px and 4x the median marker off are dropped once and the solve repeated, but never
   the majority of an image's markers or below 2 per image (that raises instead).
4. **Check sheet sizes**: each sheet's size is measured (similarity fit). A sheet more than
   max(0.5%, 1 px across it) off is a suspect; one sheet is named only if leaving it out
   makes the others agree and clearly fits best, otherwise the disagreeing sheets are
   listed. From one view this check is weak (a size error can be absorbed as
   perspective): measured on synthetic single views at 0.75 mm/px, a 97% sheet is caught
   in 0/40 layouts with 2 sheets, 24/40 with 3, 38/40 with 4; a 99% sheet in 0, 1 and 9
   of 40. With fewer than 4 sheets, or sheets close together, a warning says so.
5. **Report** RMS and max corner residual (mm) overall and per pose, and the measured
   size of each sheet.

Single image + several sheets returns a regular `Calibration`, so the existing
pipeline, residual gate and export work unchanged. This fixes known-limitation #1 when
the sheets span the plate.

## 5. The sweep (`stitch/sweep.py`)

`plate2dxf-sweep demo` writes a synthetic example of these folders.

```
calib/pose_00.png ...   sheets on the empty table, with intrinsics.json of the camera
run/empty/pose_00.png   empty table
run/plate/pose_00.png   the same poses with the plate
sweep_calib.json        written by "calibrate", used for every later plate
```

Images belong together by file name, so keep the order of the poses fixed.

- **Pose model.** With the camera intrinsics each pose is fitted as a camera position (6 unknowns)
  instead of a free mapping (8). Without `intrinsics.json` the thickness cannot be corrected.
- **Mask per pose.** The same differencing as for one photo pair, but every changed part counts:
  a plate can enter a view in two pieces.
- **Thickness.** The camera sees the top of the plate, not the table. Without a correction a point
  0.6 m beside a camera at 1 m lands 6 mm off for a 10 mm plate. The footprint is the overlap of
  the mask mapped to every height from 0 to the thickness. Using only the table and the top
  loses two corners of every hole that is seen at an angle.
- **Merge.** A point is plate only when every pose that sees it says so. One slanting view cannot
  see into two corners of a hole; the other views can.
- A plate that runs off the area the poses cover is refused, never cut off.

## 6. Measured

On the synthetic demo (2 x 2 poses at about 600 mm, 1280 x 720, 8 sheets, plate of 900 x 520 x
10 mm): outline within 0.93 mm, hole centres 0.46, 0.47 and 0.74 mm. Without the thickness
correction the outline is 4.4 mm off. With a perfect calibration the same chain gives 0.29 and
0.22 mm, so the calibration is the limit. Not measured against a ruler on real photos.

A joint fit of cameras and sheets (bundle adjustment) gave no clear gain and was dropped.
