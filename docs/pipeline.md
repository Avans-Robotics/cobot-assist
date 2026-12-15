# Photo pipeline: from two photos to a DXF

For `plate2dxf-run` and the GUI. A plate on a robot goes through the depth scan instead
([depth-scan.md](depth-scan.md)); steps D and E below are shared by both. The
code is decoupled from the camera: every stage consumes plain images (numpy BGR
arrays), so the whole pipeline runs on saved photos or synthetic scenes without
hardware. Orchestration lives in [`plate2dxf.pipeline.run_pipeline`](../src/plate2dxf/pipeline.py).

```
 empty.png ┐
           ├─► A. sanity check ─► B. differencing ─► C. calibration ─► D. contours ─► E. DXF
 plate.png ┘        (R2.6/R2.7)      (mask)             (px↔mm)         (+straighten)
                                        │                                   │
                                        └──────────► F. review overlay ◄─────┘  ─► accept ─► DXF
```

## A. Capture & sanity check
Two shots: the **empty** work surface and the surface **with the plate** (R2.4),
ideally from a fixed camera. With the RealSense D435 the backend
([`capture/realsense.py`](../src/plate2dxf/capture/realsense.py)) **locks exposure,
gain and white balance** after a warm-up so the two frames are photometrically
identical (auto-exposure drifting between shots was a real failure mode).
[`capture/two_shot.py`](../src/plate2dxf/capture/two_shot.py) then checks the pair:
same resolution? camera moved (phase correlation on the static background)? lighting
changed (border-strip brightness)? It emits warnings (R2.6/R2.7).

## B. Differencing → mask ([`diff/differencing.py`](../src/plate2dxf/diff/differencing.py))
Turns the pair into a binary plate mask (255 = plate material, 0 = background **and**
holes). Intermediate images are kept in `DiffResult.debug` (dump them with
`plate2dxf-run --debug-dir`):

| stage | meaning |
|---|---|
| `empty_aligned` | empty frame photometrically matched to the plate frame (median/MAD per channel) so a residual lighting/white-balance shift cancels (R2.3) |
| `score` | per-pixel LAB change magnitude (illumination-tolerant, not raw BGR subtraction) |
| `changed_raw` | `score` thresholded, with **shadow suppressed** (pixels that only darkened but kept their colour, a cast shadow, are removed, K6) |
| `clean` | after morphological open/close denoising |
| `solid` | the largest changed blob, filled (the plate silhouette) |
| `mask` | `solid AND clean`: plate material, with interior **holes** (unchanged regions) punched out (R1.2) |

It also reports a **confidence** (1 − competing-blob − in-plate ambiguity; a suppressed
shadow does *not* lower it) and warnings: second large blob (hand/object, R2.6c),
border clipping, suppressed shadow, low confidence.

## C. Calibration ([`calib/aruco.py`](../src/plate2dxf/calib/aruco.py))
Detects ArUco fiducials (subpixel) and computes a homography **pixels → millimetres**,
with the origin at the reference marker (R1.3, R3.2, R3.5). Two modes:
- **single reference marker** of known size: fine fronto-parallel, but limited far
  from the marker and cannot correct perspective;
- **known multi-marker layout / board**: least-squares, perspective-correcting,
  sub-0.1 mm residual. **Recommended for accuracy** (`--board`).

If no markers are found the pipeline degrades gracefully: it keeps the pixel-space
geometry and flags that metric output is unavailable (R2.5).

## D. Contours + straight-edge fitting ([`contour/extract.py`](../src/plate2dxf/contour/extract.py))
`findContours` (hierarchy) gives the outer outline and hole contours. Exploiting the
**plates-have-straight-edges** assumption, each contour is cleaned in two steps:
1. RDP (`approxPolyDP`) finds the corner *structure*;
2. each edge's dense pixel support is fit with a **robust (Huber) line**, and corners
   are recomputed as the **intersection of adjacent fitted lines**: averaging out the
   staircase/shadow noise.

This yields exact corner counts and sub-pixel edges (synthetic: rectangle 0.007 mm,
L-shape 0.007 mm, L-shape under perspective 0.29 mm). The max per-edge fit residual is
reported as a straightness/quality signal. A homography preserves straight lines, so
fitting is done in pixels and the clean polygon is mapped to mm.

## E. DXF export ([`dxf/writer.py`](../src/plate2dxf/dxf/writer.py))
Writes a closed `LWPOLYLINE` per contour (outer outline on layer `PLATE_OUTLINE`,
holes on `PLATE_HOLES`) in millimetres, AutoCAD R2010, origin at the reference
fiducial, y flipped to CAD convention (R3.1–R3.6). `read_dxf` round-trips for checks.

## F. Operator review ([`review/overlay.py`](../src/plate2dxf/review/overlay.py))
`draw_overlay` renders the detected outline/holes + status/warnings over the source
image. In the GUI the export buttons only work after **Accept**, and never without metric
geometry (R1.5). `save_debug` writes the stage montage above.

## Accuracy & limitations
Targets (R4.1): outline ±1 mm, holes ±0.5 mm, met on synthetic ground truth under
rotation, perspective ≤0.20 and noise. Known limits (real plates, off-center holes
under strong perspective, single-marker scale, low-contrast floor) are tracked in
[docs/known-limitations.md](known-limitations.md).
