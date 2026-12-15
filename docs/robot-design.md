# Robot design

How the robot, the PC and the camera work together, and why. The steps to run it are in
[robot-guide.md](robot-guide.md), the URScript library in [robot-program.md](robot-program.md),
the plate detection in [depth-scan.md](depth-scan.md).

## 1. Choices

- **The robot program is in charge.** Track, sander, safety, buttons and pop-ups stay in
  PolyScope, where the people who maintain the cell can see and change them. The PC answers
  calls and never commands motion. A PC that drives the arm over RTDE was tried first and
  dropped: it fights with the cell's own program and the track's URCap.
- **XML-RPC between them.** It is built into URScript (`rpc_factory`) and into Python's standard
  library. Digital I/O carries no data, raw sockets need more code for the same.
- **Nothing of ours runs on the controller** except the URScript. There is no OpenCV or RealSense
  there, and the safety system stays untouched.
- **Depth finds the plate.** On vacuum pots the plate floats 100 mm or more above the table: one
  flat surface, clearly higher than the rest, with the table visible through its holes. Colour
  and contrast do not matter then, and no photo of the empty table is needed.
- **The arm sands, the track only parks.** The track's URCap makes one move at a time and stops
  in between, so strokes made by the track left the disc standing at every row end. Now the
  track puts the arm over the middle of the path and stands still. Plates longer than the arm's
  reach need several parking positions: not built.
- **Accuracy.** The written target is 1 mm for the outline and 0.5 mm for holes (R4.1). Sanding
  needs 1 to 2 cm, so a scan that always works comes before the last millimetre.

## 2. What runs where

```
 robot controller: generated program + library         PC: plate2dxf-scan-server
  asks speed, force, passes                             |
  calib sweep:  p2d_begin("calib"), p2d_capture(...)--> | shots of the marker sheets
  p2d_process                                       --> | camera on the flange, table in the
                                                    <-- |   robot base, direction of the track
  plate sweep:  p2d_begin("plate"), p2d_capture(...)--> | colour and depth per pose
  p2d_process                                       --> | plate, outline, holes, DXF, STEP,
                                                    <-- |   sanding path, plot.png
  parks the track, checks every waypoint, "Accept?"     | http://<pc>:8080 shows the plot
  per part: waypoints(k, passes)                    --> | at most 120 waypoints
            landing, force mode, movep, lift-off        |
```

The track and the sander are reached through hook functions (`p2d_track_*`, `p2d_mirka_on`,
`p2d_mirka_off`). As delivered they simulate a track and only log the sander;
`make_robot_program.py --track --mirka` swaps in the real ones.

## 3. Frames

- **Table frame W**, in mm: origin at the centre of marker 0 of the reference sheet, x towards
  marker 1, y towards marker 2, z into the table. A height above the table is a negative z.
- The **calibration** solves two things from the same shots: where the camera sits on the flange
  (hand-eye), and where W lies in the robot base (`cobot/handeye.py`, `solve_robot_frame`). It needs
  three or more poses that turn the wrist clearly. The robot fetches W with `table()`.
- With shots at two or more track positions it also finds the direction of the track, and
  `table()` then returns W turned so that x runs along the track.
- Every shot comes with the flange pose (`get_actual_tool_flange_pose()`, independent of the TCP)
  and the track position, so a scan may use other poses than the calibration.
- The camera and the robot go through the same calibration, so an error in the table frame drops
  out. What remains is the hand-eye and the depth itself.

## 4. Coverage path (`plate2dxf.cobot.coverage`)

Inputs: outline and holes in W (mm), disc diameter (150), overhang (60), step (50),
`min_hole_mm` (50). Goal: even sanding with continuous motion: no stops on the
plate at corners or row ends, and the disc on the plate wherever it can stay.

- **Free area** F: where the disc centre may go. The outline shrunk by
  c = disc/2 - overhang (15 mm), minus each hole of `min_hole_mm` or more grown by c
  (smaller holes are crossed). Raster at 1 mm.
- **Edge pass:** one loop along each boundary of F (the outline and every big hole), so
  the edges get the same sanding as the middle.
- **Sections:** F one step inside the edge pass is split into boustrophedon cells (a run
  of a row that continues into one run of the next row). Each cell is a zigzag at most
  `step` apart, its turns rounded and following the edge. The row direction is the one with
  the fewest cells, then across the track (y: the arm makes the strokes).
- **Links** between edge loops and sections stay inside F (shortest path on a 4 mm grid,
  pulled straight); a lift-off and landing only where F is cut in two (a narrow neck).
  The order is exact for up to 8 pieces, else greedy.
- **Waypoints** `[x, y, blend, code]`: code 0 landing, 1 sand, 2 link (run at sanding
  speed and force: changing force mode mid-path is not defined). The blend is the movep
  blend radius: the corner arc as long as it stays in F, at most 45 % of each neighbouring
  segment; every inner waypoint has one (the robot stops where it has none), the ends 0.
- **Passes:** the path runs forward, backward, forward ...; each pass starts where the
  one before ended (the tool turns round on the spot, no link).
- **Sanding map:** Preston (pressure x time), pressure = force / disc area on the plate.
  The reply gives the share covered and how evenly (share within 25 % of the median).
  Known: corners get 1.5 to 2 times the median (the disc overhangs there, less area
  carries the force); force scaled by contact area is a later option.
- Outputs: waypoints, segments for the plot, edge loops, sections, lifts, coverage.

## 5. Calls from the robot to the PC

Server on port 50000. Return values are plain strings or number lists, so the URScript side
stays simple.

| Call | Returns |
|---|---|
| `ping()` | `"plate2dxf <version>"` |
| `status()` | the last result or error |
| `begin_scan(kind)` | `kind` = `"calib"`, `"empty"` or `"plate"`; `"OK"` or `"ERROR ..."`. A plate scan clears the plan |
| `capture(pose_name, flange_pose, track_mm)` | grabs colour and depth, writes `<pose_name>.png` and `<pose_name>.depth.png` (1-64 of `A-Z a-z 0-9 _ -`); `"OK"` or `"ERROR ..."` |
| `process(thickness_mm, pot_mm, disc_mm, overhang_mm, step_mm, min_hole_mm)` | per scan kind, below; any failure `"ERROR <reason>"` |
| `n_waypoints(passes)` | number of waypoints of the current path run `passes` times (1 to 20); 0 without a plan |
| `waypoints(k, passes)` | `[x, y, blend, code, ...]` in mm from waypoint k, at most 120, ending where the robot stands still; `[]` out of range |
| `path_mid()` | `[x, y]`: the middle of the path's box (the track parks the arm over it); `[]` without a plan |

`process` per scan kind (the last five arguments default to 0, 150, 60, 50, 0):

- calib: `"OK calibrated <n> poses, residual <r> mm rms"`, writes sweep_calib.json and
  the robot poses of the scan (flange pose, track) in sweep_calib.poses.json.
- empty: `"OK <n> empty shots"` (optional; a plate scan diffs on the latest empty scan,
  which must have every pose name of the plate scan).
- plate: `"OK <w>x<h> mm at top <top> mm (pot <p> + <t>), <n> holes, <e> edge passes,
  <s> sections, <l> lifts, <w> waypoints, covered <c> %, even <v> %"` (the operator sees
  the top height at Accept); writes DXF, STEP,
  plan.json and plot.png in `<scan>/result/`, and a smaller plot.png in the output folder
  for the plot page (`http://<pc>:8080`).
- Warnings follow the OK text after `" | "`. An ERROR reason joins all warnings with
  `"; "`, at most 200 characters (pendant popup).
- Calibration check: the server reloads sweep_calib.json when it changes. For an empty or
  plate scan, a pose whose flange moved more than 5 mm or turned more than 1 degree from
  the calibration scan, or whose track position differs more than 5 mm, gives
  `"ERROR pose <name> moved <d> mm since calibration, recalibrate"` (or `turned <a> deg`,
  `track moved <d> mm`). A calibration without stored poses is used with a warning.
  Marker method only: with depth, the flange pose places each shot.
- The plan belongs to the current plate scan: any `begin_scan`, `capture` or `process`
  drops it (`n_waypoints()` is 0 until the next successful plate `process`).

URScript takes a float list of 500 from XML-RPC and dies on 2000 (URSim 5.10.2), so
`waypoints` gives at most 120 waypoints (480 floats). A part ends where the robot stands
still anyway (the end of the path, a lift-off point, a pass's turning point); a part of 120
without one ends with blend 0, a short stop.

`waypoints(k, passes)` is indexed so the program can first check every waypoint (reach
with `get_inverse_kin_has_solution`, `is_within_safety_limits`) and then fetch them again
to sand; the program never holds the whole path. A waypoint with code 0 lifts off from the
one before (if any) and lands on it; the others are `movep` targets with their blend.

`table()` returns `[x, y, z, rx, ry, rz]`, W in the robot base, or `[]` without a robot frame.

`track()` returns `[ref_mm, scale]`: the track position `table()` holds at, and
the scale measured from calibration shots at two or more track positions (0.0 when the
direction is not known); `[]` without a hand-eye. With a known direction `table()` is W
turned so that x runs along the track. `process` takes a seventh argument `frame`: 1 when the
robot works in `table()` (rows along the track), 0 (default) for a
taught plane (rows in W). See [robot-program.md](robot-program.md) section 6.

`top()` returns the plate top above the table in mm for the current plan (0.0 without one):
measured with the depth method, pot + thickness with the marker method. The robot library
takes its working height from it.

Depth method (the server's default, `--method depth`): a plate scan needs no
empty scan and no calibration pose check (the flange pose places each shot); `process` ignores `pot_mm` and uses `thickness_mm` for the
STEP file only. Reply: `"OK <w>x<h> mm at top <top> mm (depth, table at <t>), ..."`. An
empty scan answers `"OK <n> empty shots (not needed with depth)"`. `--method markers` gives
the behaviour described above.

## 6. Program flow

1. Ask speed, force and the number of passes, again until they are within the limits.
2. Calibrate, or with `--skip-calib` fetch the last calibration from the PC.
3. Plate sweep, then `p2d_process`. Anything but `"OK ..."` stops the program with the message.
4. Work out where the track parks and check every waypoint, landing and lift-off from there
   (reach and safety limits). The first that fails stops the program. Nothing has touched the
   plate yet.
5. Show the result and ask to accept it.
6. Park the track. Per piece of the path: diagonal landing, go down until the force sensor feels
   the plate, force mode, sander on, the waypoints with `movep`, sander off, lift off.

Details and settings: [robot-program.md](robot-program.md) section 4.

## 7. URScript lessons (PolyScope 5.10)

- A list variable cannot change its length, so each part of the path is fetched inside a
  function call. A list of 500 floats from XML-RPC is fine, 2000 stops the program.
- There is no timeout on XML-RPC calls: a stalled PC blocks the program with the tool on the
  plate. A watchdog thread handles that.
- Computing between two `movep` keeps the blend. An RPC call, `sync()` or `sleep()` ends it.
- A `movep` blend under 1 mm is a runtime error, and a runtime error skips all script cleanup: the
  sander keeps running unless its URCap stops it.
- Assign a program variable inside a function with `global x = ...`. There is no `min` or `max`,
  and a function result cannot be indexed directly.
- `and` evaluates both sides: never put an operator question in a condition with another test.
- `textmsg` cuts a message at 255 characters.
- A name that a URCap of the installation also uses gives an error when the program starts. All
  our names start with `p2d_`, and `tests/test_ur_names.py` checks the rest against names of
  common URCaps.

## 8. Simulation

- **URSim**, UR's own simulator in Docker, runs the real URScript and the real calls.
- **The simulated camera** (`testing/simcam.py`, `--camera sim`) renders colour and depth from the
  flange pose it gets, through a hand-eye that is known, with D435-like noise and edges.
- **The fake track drive** (`sim/ursim/fake_festo.py`) answers like the track's URCap, also when it
  fails.

The server code is the same in simulation and on the robot. How to run it:
[robot-program.md](robot-program.md) section 7.

## 9. Known limits of the planner

- A plate with many holes splits into many pieces: over 8 the order is greedy, which gives long
  links over the plate (1.6 m on an example with four holes and 14 pieces).
- Corners get 1.5 to 2 times the usual amount of sanding: the disc overhangs there, so less area
  carries the same force. A force that follows the contact area would even that out.
- The force does not change while the disc is on the plate.
