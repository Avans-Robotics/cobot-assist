# Requirements

What the software was asked to do, written at the start of the project (version 0.8, October
2026). Comments and tests refer to these numbers. The project first aimed at photos and a DXF for
a separate path tool. The robot program, the depth scan and the sanding path came later and are
described in [robot-design.md](robot-design.md); section 1.2 shows what changed.

---

## 1. Context and scope

### 1.1 Context
A company that coats flat panels to order sands them before and between the layers of lacquer.
It has a UR cobot with a Mirka sander, but its program only sands rectangles whose size the
operator types in. Any other shape, or a panel with holes, means teaching many points by hand,
and for one-off work sanding by hand is then faster.

### 1.2 Scope
1. Capture an image of a flat plate on the work surface of the cobot.
2. Find the plate's outline and its holes and cutouts.
3. Export the geometry as a 2D DXF file.

Added since: the scan by the robot itself (phase 8), the plate found by depth (9a), the linear
track (9b), and planning and sanding the path (9c). R2.3 and R2.4 describe the photo method: the
depth scan needs one sweep and no photo of the empty table.

### 1.3 Out of scope
- More than one plate in one scan.
- Parts that are not flat, and plates with flanges, folded edges or other raised features.

---

## 2. Functional Requirements

| ID | Requirement |
|---|---|
| **R1.1** | System accepts a digital image (or live capture) of a single flat plate lying on the cobot work surface, with one or more ArUco fiducial markers of known size visible in the frame. |
| **R1.2** | System detects the plate's outer outline and any internal features (holes, slots, cutouts) of arbitrary shape. Holes are detected as "unchanged" regions enclosed within the "changed" plate region (natural consequence of the two-shot differencing approach, R2.4). |
| **R1.3** | System computes real-world scale and corrects perspective using the ArUco marker(s). |
| **R1.4** | System exports the detected geometry as a 2D DXF file containing one closed polyline for the outer outline, plus one closed polyline per internal feature. |
| **R1.5** | Operator can review the detected geometry overlaid on the source image before exporting, and reject/retry if wrong. (Light editing, for example deleting a false contour, is a future improvement, see F1.) |
| **R1.6** | System handles plates from small parts up to **2.5 m × 1.5 m** (design target with margin). Large plates may overhang the worktable; the same setup is used for every size. |

---

## 3. Input / Capture

| ID | Requirement |
|---|---|
| **R2.1** | Camera on the robot arm, with several shots stitched for large plates. Chosen over one fixed camera overhead. The camera is a RealSense D435. |
| **R2.2** | Capture aids: ArUco fiducial(s) of known size required in every frame. No contrasting mat or controlled lighting may be assumed. |
| **R2.3** | System must be robust to varied plate colors and coatings (including dark and glossy), reflections, and ambient workshop lighting variation. The sample plates were mostly white and matte; the worst case stays the requirement. |
| **R2.4** | **Primary capture method: two-shot differencing.** Operator captures (a) empty work surface and (b) work surface with plate. Plate geometry is derived from the difference. ArUco fiducial(s) present in both shots for scale and to verify camera has not moved. |
| **R2.5** | **Fallback capture method: single-shot segmentation.** If the differencing pipeline reports low confidence (lighting changed, fiducials moved, excessive noise), fall back to classical single-image segmentation and warn the operator that accuracy may be reduced. |
| **R2.6** | System must detect and warn when: (a) ArUco fiducials have moved between the two shots (camera shifted), (b) lighting changed substantially between shots, (c) something other than the plate appears to have changed (e.g. operator's hand still in frame). |
| **R2.7** | Camera must be **fixed and rigid** relative to the work surface between the two captures of the primary flow. (Handheld is excluded for the primary flow; end-effector mounting requires verified pose repeatability.) |

---

## 4. Output

| ID | Requirement |
|---|---|
| **R3.1** | Format: **DXF (2D)**. |
| **R3.2** | Units: millimetres. |
| **R3.3** | Outer contour and each hole/cutout as separate closed `LWPOLYLINE` entities (DXF AutoCAD R2010 or later). |
| **R3.4** | Layers: outer contour on layer `PLATE_OUTLINE`; holes/cutouts on layer `PLATE_HOLES`. Named layers allow downstream tooling to distinguish them trivially. |
| **R3.5** | Coordinate origin: at the ArUco reference fiducial, with X/Y axes aligned to its frame. Origin and orientation documented in a short "DXF spec" note shipped with the software. |
| **R3.6** | Polylines (not splines) for MVP. Spline output is a future improvement (F2). |
| **R3.7** | Optional **STEP** export next to the DXF, for path tools that take a solid: one solid, the outline with holes extruded by a configurable plate thickness (default 10 mm), AP214, millimetres. X/Y identical to the DXF (R3.5); plate bottom on the work surface at z = 0, top face at z = +thickness. Faces are polygons (same contour as the DXF, R3.6). Needs the optional OpenCASCADE extra (`.[step]`); without it STEP export is disabled with an install hint. |

---

## 5. Accuracy

| ID | Requirement |
|---|---|
| **R4.1** | Target accuracy: **outer outline within ±1 mm; hole positions within ±0.5 mm**, measured at the maximum plate size (R1.6). |
| **R4.2** | Achieved accuracy validated against ground-truth plates and reported per-axis (mm/pixel, perspective residual) in the validation report. Done on synthetic plates only; not yet on real plates. |

---

## 6. Deployment and Operator Workflow

| ID | Requirement |
|---|---|
| **R5.1** | A desktop app with capture, preview and export, and command-line tools. On the robot: the pendant, with a plot page on the PC. |
| **R5.2** | Runs on a standard Windows workstation. Developed and used on Linux; UNVERIFIED on Windows. |

---

## 7. Project Scope and Quality

| ID | Requirement |
|---|---|
| **R6.1** | Scope: a first version for pilot use, robust enough for an operator to use on real jobs, with sensible error handling and a basic UI. |
| **R6.3** | Out of scope as listed in §1.3. |

---

## 8. Future improvements

| ID | Item |
|---|---|
| **F1** | Operator light-editing in the preview overlay (delete spurious contours, adjust shadow boundaries). |
| **F2** | Spline output in DXF, if downstream prefers smoother curves over polylines. |

---

## 9. Risks

| ID | Risk | Severity | Mitigation |
|---|---|---|---|
| **K1** | Glossy/dark plates defeat segmentation under uncontrolled lighting. | **Low** (downgraded) | Two-shot differencing (R2.4) sidesteps single-image segmentation almost entirely. Single-shot fallback (R2.5) accepts reduced accuracy. |
| **K6** | Plate shadow may be misclassified as part of the plate in the difference image. | Medium | Shadow-suppression in the differencing pipeline (work in illumination-invariant color space; use ArUco to estimate light direction). Validate on real plates. |
