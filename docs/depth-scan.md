# Depth scan: the plate from its height

**Status (December 2026):** used on a real UR10e cell. A U-shaped plate of 710 x 330 mm came out
right in five scans out of five, in different places on the table. A glossy white plate of 1526 x
595 mm needed wider settings and the lamps off (section 3). The table in section 4 was measured
in simulation.

The D435's depth finds the plate by its height above the table. Per plate: one sweep, no
empty scan, no typed height, no need for contrast between plate and table. The marker
sheets are only needed for the calibration, once per mounting of the camera.

## 1. How it works

1. **Calibration (once per camera mounting).** The marker sweep as before
   (`p2d_begin("calib")`, 3 or more poses that differ in rotation). It gives the table frame
   W in the robot base and the camera on the flange (the hand-eye).
2. **Per shot** the server saves the colour image, the depth aligned to it
   (`<pose>.depth.png`, median of 5 frames) and the flange pose. Flange pose and hand-eye
   place every depth pixel in W. The poses need not repeat the calibration poses.
3. **Level.** The height at which the most area lies, at least 20 mm above the table, is the
   plate top.
4. **Plane.** A plane is fitted to the largest patch at that level: the plate may lie a
   little tilted and the calibration is never exact.
5. **Votes.** Every pixel of every shot votes where its ray crosses that plane: *plate* when
   its depth lies within 4 mm of the plane, *open* when it sees something lower, nothing
   when it has no depth. A point is plate when more shots say plate than open; a tie is
   open, so one shot that is off cannot make the plate larger.
6. **Gaps.** Gaps narrower than 8 mm are closed. A patch nobody has depth for (glare) is
   plate when plate lies within 30 mm on both sides. A hole the table was seen through
   stays a hole whatever its size. A larger area without depth is kept as a hole, with a
   warning naming its position.
7. **Checks.** The plate is refused (`ERROR ...`, the robot program stops) when:
   - the shots disagree: a solid area (wider than 7 mm) that one shot calls plate and another
     open, over 1.5 % of the plate. One shot taken while moving, or a pose that is off.
   - an area without depth wider than 30 mm lies along the plate's outer edge while the
     table is seen elsewhere: glare, or something dark there. The edge there would be a guess.
   - the plate top is more than 15 mm higher at one end than at the other: the robot works
     at one height.
   - the table is seen more than 15 mm away from where the calibration puts it.
   - the calibration poses turned the wrist less than 4 degrees about a second axis
     (`turn_deg` in sweep_calib.json): the camera's place on the flange is not known well
     enough. A set within 1.5 degrees fitted to 0.3 mm and still put the tool 23 to 27 mm off
     (simulated). A calibration on a real UR5e turned 10.7 degrees.

   A warning, not a refusal: something else of plate size stands 20 mm or more above the
   table (the largest flat area is taken as the plate), a plate thinner than twice the
   tolerance (see section 3), a table that returns no depth.
8. **Result.** Outline and holes as in the marker scan (DXF, STEP, stroke plan, plot). The
   plate top is the plane's height at the plate centre; the robot fetches it with `top()`.

Code: `plate2dxf.stitch.depth.run_depth`, `plate2dxf.cobot.server` (`method="depth"`).

Heights are in W. The robot reaches a point in W through the same calibration the camera
measured it with, so the table frame drops out. What remains is the hand-eye (camera on the
flange) and the depth itself.

## 2. Use

```
plate2dxf-scan-server --camera d435 --boards boards.json --out data/<session>
```

Depth is the default method. Options:

| Option | Default | Meaning |
|---|---|---|
| `--method markers` | depth | the earlier way: empty and plate sweep from the calibrated poses, typed thickness and pot height |
| `--depth-tol-mm` | 4 | depth within this of the plate plane is plate. Must stay below the plate thickness when pots show through holes |
| `--min-height-mm` | 20 | the plate top lies at least this far above the table |
| `--max-depth-mm` | 3000 | readings further from the camera than this are dropped. Set it between the table and the floor: a lamp mirrored in a glossy plate reads deeper than the floor |
| `--max-disagree` | 1.5 | % of the plate the shots may disagree on before it is refused |
| `--top-offset-mm` | 0 | added to the measured top. The one number to tune when the tool lands a little high or low on a real plate |

Robot program (`scripts/make_robot_program.py`, default `--method depth`): calib sweep, pop-up
"Remove the sheets, place the plate", plate sweep, checks, Accept, rows. The Accept text
reads `OK 1002x602 mm at top 111.1 mm (depth, table at +1), 3 holes, ...`:

- `top`: plate top above the table as measured.
- `table at +1`: where the depth sees the table. It should read 0. More than 5 mm off gives
  a warning: the calibration or the depth scale is off by about that much.

`p2d_process` takes the top from the PC. A top outside 0 to `p2d_max_top_mm` (400) stops the
program. The generated program also stops when the library in BeforeStart is older than it
needs (`p2d_lib_version`): PolyScope keeps its own copy of a Script node's file.

## 3. Limits

- **The plate must stand clear of the table.** On pots or blocks of 30 mm or more it works
  (simulated). Lying 10 mm above the table at 0.8 m it is refused, not guessed: plate and
  table are one level to this depth. Use `--method markers` for such plates.
- **Camera distance.** The D435 measures from about 0.2 m (848 x 480 depth, the mode used)
  upwards. Keep 300 mm or more between camera
  and plate top.
- **Thin plates on supports.** A pot or block top lies one plate thickness below the plate
  top. With a plate thinner than about 8 mm (twice the tolerance) a support that sticks out
  past the plate's edge counts as plate: simulated with 3 to 6 mm plates, the rows ran up to
  47 mm past the edge. A hole over a pot then reads as plate too. Keep the supports under
  the plate, or use `--method markers`. The server warns when the typed thickness is below
  8 mm.
- **Glossy plates.** Ceiling lamps mirror in the plate and read far too deep: false holes, or a
  refused plate. Switch the lamps above the table off, and start the server with
  `--depth-tol-mm 8 --max-depth-mm 1400 --max-disagree 10` (1400 was right for a floor at 1650 mm).
  Where a lamp is mirrored in every shot, no setting helps: take shots from more positions.
- **Too few shots.** Every part of the plate must be seen in several shots from different
  positions. A small curved plate came out with four false holes from a few quickly chosen poses.
- **Glare and dark spots.** A spot without depth up to 30 mm is filled; wider along the edge
  is refused (above). With the depth method, do not lay the black cloth: it may return no
  depth next to the plate.
- **Small holes and slots.** Holes under about 20 mm and slots under about 15 mm can be
  lost, and a 30 mm hole reads as about 23 mm (simulated, base case). For sanding with a
  150 mm disc that is fine; the DXF is then not exact.
- **Two plates.** The largest flat area wins; a second one gives a warning. Two plates
  closer than about 8 mm merge into one.
- **Holes nobody saw through** (a table that returns no depth, such as some black cloth):
  kept as holes when wider than 30 mm, with a warning; filled when smaller.
- The outline is the plate top. Depth edges are a few mm soft; for sanding with 60 mm
  overhang that is enough, for R4.1 (1 mm) it is not.

## 4. What it tolerates (simulated)

`python scripts/depth_tolerance.py`: a 900 x 520 mm plate with a cut-out corner, a chamfer
and three holes, top 110 mm above the table, four poses about 700 mm above the table. The
base case is what a D435 is expected to give: noise 1 mm rms at 0.5 m growing with the
distance squared, a 50 mm stereo baseline (no depth in a band next to raised edges), edges
fattened by 2 px, depth in whole mm. Every row changes one thing. Pass: outline within
10 mm, top within 3 mm, the three holes found and no extra one.

| Case | Outline (mm) | Hole centre (mm) | Holes | Top error (mm) | Noise seen (mm) | Disagree (%) | Result |
|---|---|---|---|---|---|---|---|
| perfect depth | 0.7 | 0.5 | 3/3 | -0.0 | 0.3 | 0.0 | pass |
| base case | 2.1 | 1.0 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| noise 2 mm at 0.5 m | 2.2 | 1.1 | 3/3 | +0.2 | 2.0 | 0.0 | pass |
| noise 3 mm at 0.5 m | 2.1 | 1.4 | 3/3 | +0.3 | 2.2 | 0.0 | pass |
| noise 4 mm at 0.5 m | 1.9 | 1.8 | 3/3 | +0.3 | 2.2 | 0.0 | pass |
| noise 6 mm at 0.5 m | 1.9 | 1.8 | 3/3 | +0.4 | 2.3 | 0.0 | pass |
| noise 3 mm, tolerance 8 mm | 2.1 | 2.3 | 3/3 | +0.2 | 3.6 | 0.0 | pass |
| 2 % of the pixels lost | 2.1 | 0.6 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| 5 % of the pixels lost | 2.1 | 0.6 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| 10 % of the pixels lost | 2.1 | 0.6 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| 20 % of the pixels lost | 2.1 | 1.0 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| edges fattened 4 px | 4.2 | 0.8 | 3/3 | +0.5 | 1.4 | 0.0 | pass |
| edges fattened 8 px | 8.6 | 0.7 | 3/3 | +0.9 | 1.4 | 0.0 | pass |
| depth scale -2 % | 8.7 | 3.4 | 3/3 | +12.1 | 1.4 | 0.6 | fail |
| depth scale -1 % | 2.9 | 2.9 | 3/3 | +6.2 | 1.4 | 0.0 | fail |
| depth scale +1 % | 4.3 | 3.2 | 3/3 | -5.7 | 1.4 | 0.0 | fail |
| depth scale +2 % | 6.5 | 5.0 | 3/3 | -11.6 | 1.5 | 0.3 | fail |
| cameras 200 mm higher | 3.1 | 2.3 | 3/3 | +0.3 | 1.9 | 0.0 | pass |
| cameras 400 mm higher | 3.6 | 1.9 | 3/3 | +0.4 | 2.1 | 0.0 | pass |
| table gives no depth | 2.1 | 1.0 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| hand-eye 2 mm sideways | 3.8 | 1.5 | 3/3 | +0.2 | 1.4 | 0.0 | pass |
| hand-eye 5 mm sideways | 6.7 | 4.6 | 3/3 | +0.3 | 1.5 | 0.0 | pass |
| hand-eye 10 mm sideways | 11.7 | 9.6 | 3/3 | +0.3 | 1.6 | 0.0 | fail |
| hand-eye 20 mm sideways | 21.9 | 19.7 | 3/3 | +0.4 | 2.1 | 0.0 | fail |
| hand-eye 2 mm along the view | 2.1 | 0.8 | 3/3 | -1.7 | 1.4 | 0.0 | pass |
| hand-eye 5 mm along the view | 3.5 | 1.1 | 3/3 | -4.7 | 1.4 | 0.0 | fail |
| hand-eye 10 mm along the view | 4.3 | 1.3 | 3/3 | -9.7 | 1.4 | 0.0 | fail |
| hand-eye tilted 0.25 deg | 4.7 | 2.6 | 3/3 | +0.2 | 1.5 | 0.0 | pass |
| hand-eye tilted 0.5 deg | 7.5 | 5.3 | 3/3 | +0.2 | 1.7 | 0.0 | pass |
| hand-eye tilted 1 deg | 12.7 | 10.8 | 3/3 | +0.1 | 2.0 | 0.0 | fail |
| hand-eye tilted 2 deg | 23.8 | 18.8 | 1/3 +29 | -0.1 | 2.1 | 5.9 | rejected |
| hand-eye turned 0.5 deg about the view | 3.6 | 1.4 | 3/3 | +0.3 | 1.4 | 0.0 | pass |
| hand-eye turned 1 deg about the view | 5.9 | 2.5 | 3/3 | +0.4 | 1.4 | 1.1 | pass |
| hand-eye turned 2 deg about the view | 10.5 | 4.8 | 3/3 | +0.6 | 1.5 | 3.3 | rejected |
| one shot 10 mm sideways | 9.6 | 6.6 | 3/3 | +0.5 | 1.4 | 0.4 | pass |
| one shot 30 mm sideways | 29.2 | 0.7 | 2/3 +1 | +1.0 | 1.7 | 2.3 | rejected |
| one shot 60 mm sideways | 58.0 | 4.0 | 2/3 +2 | +1.6 | 2.0 | 2.0 | rejected |
| one shot turned 2 deg | 11.0 | 4.5 | 3/3 | +0.3 | 1.4 | 0.6 | fail |
| one shot turned 5 deg | 26.6 | 10.9 | 3/3 | +0.3 | 1.6 | 2.2 | rejected |
| no depth in a 300 x 150 mm bite at the edge | 145.9 | 1.0 | 3/3 | +0.2 | 1.4 | 0.0 | rejected |
| no depth in a 60 mm stripe across | 260.0 | 1.0 | 2/3 | +0.2 | 1.4 | 0.0 | rejected |
| no depth in a 20 mm spot on the edge | 2.1 | 1.0 | 3/3 | +0.2 | 1.4 | 0.0 | pass |

"rejected" means the scan refused the plate with the reason (right for the cases that
would fail, a false alarm for the others). What this says:

- **Noise and missing depth are not the worry**: 6 mm noise and 20 % lost pixels still pass.
- **A shot that is off is refused**, not merged in: 30 mm sideways or 5 degrees turned.
  Left: one shot turned 2 degrees gives 11 mm, just over the line, unnoticed.
- **Glare along the edge is refused**; a 20 mm spot passes.
- **The plate top hangs on two things**: the depth scale (1 % off gives 6 mm at this
  distance) and the hand-eye along the view (1 mm per mm). Both show as "table at ..." in the
  result text when they disagree with each other, and `--top-offset-mm` takes a constant
  error out. A hand-eye that is off along the view does not show: the table frame takes the
  same error. Sand mode lands 30 mm above the measured top and finds the plate by touch
  (a guarded move down to 25 mm below the measured top), so a top off by up to 25 mm still
  sands; more stops the program before the Mirka starts.
- **The outline hangs on the hand-eye**: 5 mm sideways or 0.5 degrees is fine, 10 mm or
  1 degree is not. On real arms the fit was 1 to 8 mm, so this is the number to watch in the
  calibration result.

Whole flow on the simulated robot and camera (hand-eye from the marker shots, then depth):

| Run | Result |
|---|---|
| Scan server, 1000 x 600 plate with three holes on 100 mm pots (pytest) | 1002 x 602 mm, outline within 2.1 mm, hole centres 2.5 mm, top 111.1 mm for 110 |
| Same, 500 x 300 plate, top 30 mm above the table | outline within 2.1 mm, top 30.8 mm |
| URSim 5.10.2, UR10, arm only (`scripts/ursim_b1.py --modes notrack`) | tool on the planned rows within 0.4 mm; against the true plate 1.1 mm sideways and 1.5 mm in height |

## 5. Measuring your own camera and plates

Do this first with a new camera, or a plate with another finish.

**A. Camera alone, no robot (15 minutes).** Camera fixed 500 to 700 mm above a table,
looking down. A white plate with a hole on blocks; measure block height, plate size and hole
with a ruler.

```
python scripts/depth_probe.py --out data/depth_probe/white_100mm     # Enter per shot, q ends
plate2dxf-depth-report data/depth_probe/white_100mm
```

Each shot is taken alone and the table is found in its own depth. Per shot the report gives:
share of pixels with depth, plate top above the table, plate size, holes, depth noise on the
plate. Pictures land in `<out>/depth_report/`: look at them before believing the numbers.
Repeat with: blocks of 100 and 200 mm, bare table and black cloth, lamp light and daylight
by the window, camera at 500 and 700 mm.

Pass: top within 3 mm of the ruler (10 mm is the limit), size within 10 mm, the hole found,
`ok` true (the report refuses a plate with large areas without depth along its edge). Look
at `<pose>.depth.jpg`: black on the plate is missing depth.

**B. On the robot (30 minutes).** Camera on the bracket. Calibrate on the sheets with the
generated program (3 minutes), or reuse the calibration if the camera has not moved since.
Then either run the depth test program (`scripts/make_robot_program.py`, hover only), or move
the arm on the pendant and take shots by hand:

```
python scripts/depth_probe.py --out data/depth_probe/robot_100mm --robot <robot-ip>
plate2dxf-depth-report data/depth_probe/robot_100mm --calib data/<session>/sweep_calib.json
```

`--robot` only listens on the robot's primary interface; nothing is sent. The report merges
the shots as the server does and adds per shot where it sees the table and the plate.
`table_spread_mm` and `plate_spread_mm` are the hand-eye error in height.

Pass: table within 5 mm of 0 in every shot, spread under 5 mm, plate top within 5 mm of the
ruler, outline within 10 mm.

If A fails on a white plate (large areas without depth): try the camera's laser power and
the "High Accuracy" preset in the RealSense viewer first, and note what helped. The marker
scan remains the fallback.
