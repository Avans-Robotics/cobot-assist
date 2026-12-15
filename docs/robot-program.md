# The robot program and its library

For whoever builds or changes the program on the robot. The PolyScope program is in charge of
all motion, force mode, the sander and the track; the PC only answers calls. Everything the
program needs is in one URScript file, `ur/plate2dxf_sand.script`.

`scripts/make_robot_program.py` writes a complete program from recorded poses, and that is how
the real cell ran: see [robot-guide.md](robot-guide.md). This document explains the library
underneath, for when you want to build the program from PolyScope nodes or change how it works.
Why it is built this way: [robot-design.md](robot-design.md).

## 1. Settings

- PC: `plate2dxf-scan-server --camera d435 --boards boards.json` (XML-RPC on port 50000,
  the plot page on `http://<pc>:8080`). Put the plot page on a screen next to the cell.
  The server finds the plate from the camera's depth ([depth-scan.md](depth-scan.md)): one
  plate sweep, no empty sweep, and the plate top is measured. Then leave the empty sweep
  and the pop-up between the sweeps out of the programs below; the thickness is only used
  for the STEP file. With `--method markers` the server works as sections 3 and 4 describe:
  empty and plate sweep from the calibrated poses, plate top = `p2d_pot_mm` + thickness.
- Robot: PolyScope 5.10 or later, the robot and the PC on the same network, the TCP set in
  the installation to the lowest point of the mounted tool, on the tool axis (the disc
  face of the sander).
- Copy `plate2dxf_sand.script` to your own folder on the robot
  ([robot-guide.md](robot-guide.md) section 1). Set the configuration either in the block at
  its top or with Assignment nodes right after the Script node in BeforeStart (every value is
  read when a call needs it, so both work).
  Each variable has a comment; the important ones:

| Variable | Meaning |
|---|---|
| `p2d_url` | the scan server, `"http://<pc>:50000/RPC2"` |
| `p2d_table` | the table plane (section 2), assigned in the program |
| `p2d_sand_q`, `p2d_tool_rz` | set by `p2d_keep_wrist()` (section 2) |
| `p2d_use_track` | `True`: the track parks the arm once, then the arm sands the whole plate; `False` on an arm without a track |
| `p2d_track_dir` | `1` or `-1`: how the track position maps to table x (section 6) |
| `p2d_track_ref_mm`, `p2d_track_min_mm`, `p2d_track_max_mm` | track position at which the table plane was taught; track range the park position must lie in |
| `p2d_track_margin_s` | a track move may take this much longer than distance / speed (15 s), else the program lifts off and stops |
| `p2d_arm_x_mm` | track mode: table x of the tool at `p2d_track_ref_mm`; the track parks so the middle of the path is here |
| `p2d_pot_mm` | pot height, table to the bottom of the plate, measured; `0` with the plate on the table |
| `p2d_disc_mm`, `p2d_overhang_mm`, `p2d_step_mm`, `p2d_min_hole_mm` | sanding plan: disc, how far it may stick out over an edge, distance between rows, smallest hole to go around (150 / 60 / 50 / 50) |
| `p2d_safe_mm`, `p2d_land_deg`, `p2d_land_mm` | travel height above the plate; angle and length of the diagonal landing and lift-off |
| `p2d_sand` | `False` = hover mode (section 5), `True` = force mode and Mirka |
| `p2d_hover_mm` | hover mode: tool height above the plate (at least 5) |
| `p2d_touch_mm`, `p2d_contact_mm_s`, `p2d_contact_extra_mm`, `p2d_contact_n` | sand mode: the landing ends 30 mm above the measured top; the disc then goes down at 20 mm/s until the force sensor reads 10 N for 3 control cycles, at most 25 mm below the measured top |
| `p2d_rpc_timeout_s` | sand mode: a path fetch the PC has not answered after 5 s with the tool on the plate stops the Mirka and the program |
| `p2d_vacuum_do` | digital output of the vacuum pots, switched on by `p2d_vacuum_on()`, -1 none |
| `p2d_max_speed_mm_s`, `p2d_max_force_n` | highest speed (100 mm/s) and force (40 N) the operator may enter |
| `p2d_max_passes` | most passes over the whole plate the operator may enter (5) |
| `p2d_joint_speed`, `p2d_joint_acc` | the first move to the plate (MoveJ), rad/s and rad/s^2 |
| `p2d_auto_accept` | leave `False`; `True` skips the Accept question (simulator only) |

## 2. The table plane

With 3 or more calibration poses that vary the wrist, this section is not needed: the server
solves the table frame from the calib shots and flange poses, and `p2d_load_table()` fetches it
(see `scripts/make_robot_program.py`; the fit was 1 to 8 mm on real arms). The taught plane below is the
alternative.

The scan server reports the plate in its table frame W, in mm. W is fixed by the
reference marker sheet that lies on the table during the calibration (sheet 0 of the
printed set, the one with markers 0 to 3):

- origin: the centre of marker 0, the top left marker of the printed sheet;
- x: from marker 0 towards marker 1 (to the right on the printed sheet);
- y: from marker 0 towards marker 2 (towards the bottom of the printed sheet);
- z: into the table (the sheet lies face up).

Lay the reference sheet with its x along the track (track mode), then teach the same frame
as a plane feature:

1. Installation > Features > Plane, name it e.g. `Table`. Teach the three points with a sharp
   tip on the sheet, with its TCP active (mount a pointer if the tool has no tip): the origin on the centre of marker 0, the x direction on the
   centre of marker 1, the y direction on the centre of marker 2. Taught in this order the
   plane's z points into the table.
2. Note the track position while teaching: that is `p2d_track_ref_mm`.
3. In each program, after the Script node: Assignment `p2d_table = Table`.
4. Recommended: in the program, before `p2d_check_path`, move the arm above the middle of
   the table in the arm configuration to sand in (elbow up, tool down) and call
   `p2d_keep_wrist()`. The checks and the first move to the plate then take the inverse
   kinematics solution nearest to it and keep the wrist angle, which matters with a cable on
   the wrist. Without it they take the solution nearest to where the arm is when sanding
   starts, and the wrist can turn up to about half a turn.

`p2d_check_params` (called by `p2d_check_path`) stops the program while `p2d_table` is
still `p[0, 0, 0, 0, 0, 0]`, and when its z does not point down in the base frame: then
the plane was taught with other points or in another order. Teach it again as above.

A table point (x, y) at h mm above the table is then
`pose_trans(p2d_table, p[(x - p2d_track_dir * (trackpos - p2d_track_ref_mm)) / 1000, y / 1000, -h / 1000, 0, 0, p2d_tool_rz])`
(`p2d_table_pose(x, y, h)` in the script).

## 3. plate2dxf_calib (once, and after the camera or the table moved)

With the marker sheets on the table, no plate. The same scan poses are used for every
scan later on: teach them here and copy the Move nodes to plate2dxf_sand.

```
BeforeStart
  Script (File): plate2dxf_sand.script
  p2d_table = Table
Robot Program
  p2d_begin("calib")
  MoveJ  scan_pose_00 ; Wait 0.3 ; Script line: p2d_capture("pose_00")
  MoveJ  scan_pose_01 ; Wait 0.3 ; Script line: p2d_capture("pose_01")
  ...                                  (one per scan pose, names pose_00, pose_01, ...)
  result = p2d_process(10)             (thickness is not used for a calibration)
  Popup: result
```

- In track mode, move the track to each pose's track position before the MoveJ:
  `d = x - p2d_trackpos()`, `p2d_track_move(x, 100)`, `p2d_track_wait(d, 100)`; the
  capture sends the track position along with the flange pose.
- The robot must stand still at each capture (the Wait).
- Teach the scan poses above the table in the arm configuration used for sanding (elbow
  up, tool down). Without `p2d_keep_wrist()`, the first move of `p2d_sand_path` is a MoveJ to
  the inverse kinematics solution nearest to where the arm is: from a pose facing away
  from the table the arm reaches over its shoulder, and the path then runs the elbow into
  its joint limit (protective stop C150A0, seen in URSim). The checks test every target
  pose, not the arm configuration on the way.
- The names must be the same in every scan: the PC compares the empty and the plate shot
  of the same name. Allowed characters: `A-Z a-z 0-9 _ -`. The empty and plate scans must
  use the same poses (and track positions) as the calibration.

## 4. plate2dxf_sand

```
BeforeStart
  Script (File): plate2dxf_sand.script
  p2d_table = Table
Robot Program
  thickness = operator input (float), "Plate thickness (mm)"
  speed     = operator input (float), "Sanding speed (mm/s)"
  force     = operator input (float), "Sanding force (N)"
  passes    = operator input (integer), "Passes over the whole plate (1 to 5)"
  p2d_check_params(speed, force, passes)
  # empty sweep: pots in place, no plate
  p2d_begin("empty")
  MoveJ scan_pose_00 ; Wait 0.3 ; p2d_capture("pose_00")
  ...
  p2d_process(thickness)
  Popup (blocking): "Place the plate on the pots, then press Continue"
  # plate sweep: the same poses and names
  p2d_begin("plate")
  MoveJ scan_pose_00 ; Wait 0.3 ; p2d_capture("pose_00")
  ...
  result = p2d_process(thickness)
  p2d_check_path(speed, force, passes)
  p2d_accept(result)
  p2d_sand_path(speed, force, passes)
```

Operator inputs: an Assignment node with "Operator" as the value source, or the URScript
call `request_float_from_primary_client("Plate thickness (mm)")`. Untick "Program loops
forever" in the program settings: one plate per run.

The same two programs as plain URScript bodies (after the library; `scan_q` holds the
taught joint positions, here three poses, without a track):

```
# plate2dxf_calib
p2d_table = Table
scan_q = [[1.17, -1.6, 1.6, -1.57, -1.57, 0], [1.57, -1.6, 1.6, -1.57, -1.57, 0], [1.97, -1.6, 1.6, -1.57, -1.57, 0]]
scan_names = ["pose_00", "pose_01", "pose_02"]
p2d_begin("calib")
i = 0
while i < 3:
  movej(scan_q[i], a=1.4, v=1.05)
  sleep(0.3)
  p2d_capture(scan_names[i])
  i = i + 1
end
popup(p2d_process(10), "plate2dxf")
```

```
# plate2dxf_sand (scan_q, scan_names as above)
def p2d_sweep(kind, thickness_mm):
  p2d_begin(kind)
  i = 0
  while i < 3:
    movej(scan_q[i], a=1.4, v=1.05)
    sleep(0.3)
    p2d_capture(scan_names[i])
    i = i + 1
  end
  return p2d_process(thickness_mm)
end

p2d_table = Table
thickness = request_float_from_primary_client("Plate thickness (mm)")
speed = request_float_from_primary_client("Sanding speed (mm/s)")
force = request_float_from_primary_client("Sanding force (N)")
passes = request_integer_from_primary_client("Passes over the whole plate (1 to 5)")
p2d_check_params(speed, force, passes)
p2d_sweep("empty", thickness)
popup("Place the plate on the pots, then press Continue", "plate2dxf", blocking=True)
result = p2d_sweep("plate", thickness)
p2d_check_path(speed, force, passes)
p2d_accept(result)
p2d_sand_path(speed, force, passes)
```

What the calls do:

- `p2d_check_params(speed, force, passes)`: speed 1 to `p2d_max_speed_mm_s`, force above 0
  and at most `p2d_max_force_n`, passes a whole number from 1 to `p2d_max_passes`, hover
  height at least 5 mm, travel height above the landing rise, and the table plane
  (section 2). Stops with a message naming the value. Call it right after the operator
  inputs, before anything moves; `p2d_check_path` and `p2d_sand_path` call it again.
- `p2d_process(thickness)` on the plate scan: the PC finds outline and holes, writes the
  DXF and STEP and plans the sanding path. The result text starts with `OK` and names the
  size, the plate top, holes, edge passes, sections, lifts, waypoints, the share of the
  plate covered and how evenly. Anything else stops the program with the
  PC's message. The working height `p2d_top_mm` comes from the PC (`top()`); the checks
  refuse a top outside 0 to `p2d_max_top_mm` (400 mm).
- `p2d_check_path(speed, force, passes)` first works out where the track parks: the
  middle of the path at `p2d_arm_x_mm` (track mode; the park position must lie in the track
  range), else where the track stands. With the track parked there it fetches every
  waypoint of the path run `passes` times and checks every target the sanding moves to:
  each waypoint, and per landing and lift-off the far end of the diagonal, at their own
  height and at travel height. Each is checked for an inverse kinematics solution and the
  safety limits. The first that fails stops the program with
  `waypoint <k>: cannot reach x=... y=... h=...`. Nothing has moved yet.
- `p2d_accept(result)` asks the operator `<result> | See the plot on the PC screen. Sand
  this plate?`. The plot page shows the outline, the holes and the path. No stops the
  program.
- `p2d_sand_path(speed, force, passes)`: the track goes to its park position and stands
  still from then on. Per piece of the path (from one landing to the next lift-off): travel
  at `p2d_safe_mm` above the plate to the landing start, diagonal landing onto the first
  waypoint along the path's first leg. Sand mode:
  1. The landing ends `p2d_touch_mm` (30) above the measured top. The force sensor is
     zeroed there, with the disc in the air and standing still.
  2. A guarded move goes straight down at `p2d_contact_mm_s` (20 mm/s) until the sensor
     reads `p2d_contact_n` (10 N) for 3 control cycles, ignoring the first 0.2 s (the
     UR10e's force precision is 5 N). It goes at most `p2d_contact_extra_mm` (25) below the
     measured top. If it finds nothing, the program lifts off and stops before the Mirka
     starts.
  3. `force_mode` on the table z presses with `force` N from where the disc touched. The
     path runs at that height, so force mode never works far from its setpoint (URSim stops
     with C204A1 when force mode pulls the tool 50 mm off it).
  4. After 0.5 s the Mirka starts.

  `p2d_spin_land` (`make_robot_program.py --spin-land`, off by default) replaces 3 and 4: from
  the contact the disc goes straight up `p2d_land_rise()` (30 mm), back along the path
  `p2d_land_run()` (52 mm), the Mirka starts, and the spinning disc goes down the 30 degree
  diagonal onto the contact height; then force mode. The disc never starts standing on the
  plate. `p2d_spin_lift` (`--spin-lift`): at a lift-off force mode ends first and the Mirka
  spins on the diagonal lift-off, off at its top. Both ran in URSim only, UNVERIFIED on a
  real plate.

  The path: the arm runs the waypoints with `movep` at one tool speed, `speed`, and the
  blend radius the PC gives each waypoint, so it rounds every corner and never stops on
  the plate except where the path ends, lifts off or a pass turns round. The PC plans an
  edge pass along the outline and around holes of `p2d_min_hole_mm` and more, and a zigzag
  one step inside it; moves between them stay on the plate where they can, a lift-off and
  landing is only needed where the plate's free area is cut in two. With `passes` > 1 the
  path runs forward, backward, forward ...: each pass starts where the one before ended.
  The robot fetches the waypoints in parts of up to 120 that end where it stands still
  anyway; only a part of 120 without such a point ends with a short stop. End of a piece:
  Mirka off, `end_force_mode()`, diagonal lift-off along the last leg (`p2d_spin_lift`:
  Mirka off at its top). Every stop of the program by this script
  (`p2d_fail`) switches the Mirka off first. A fetch the PC answers with `[]` (a new scan
  was started, or the server restarted) lifts off and stops. A server that is gone makes the
  XML-RPC call fail with a runtime error: the program stops where it is, and the Mirka hooks
  cannot stop the tool then (section 6.4).
- The track stands still while the arm sands, so the speed slider slows all of the
  sanding.
- Track deadlines: every wait for the track may take distance / speed plus
  `p2d_track_margin_s`. Longer: Mirka off, force mode off, tool straight up by
  `p2d_safe_mm`, and the program stops with a message.

The program state is on output integer register `p2d_reg` (40): 0 travel, 1 landing,
2 on the plate, 3 lift-off. The simulated track position is on output float register 40.

Do not touch the PC while the robot sands: a long path (several passes) is fetched in
parts, with the disc on the plate, and URScript has no timeout on that call. A watchdog
thread stops the Mirka and the program when a fetch takes longer than `p2d_rpc_timeout_s`
(5 s); the arm then stands with the disc on the plate (lift it with the Move tab). Do not
start a new scan on the PC between the check and the end of the sanding either: the robot
would sand the path of the new plan.

## 5. Hover mode

With `p2d_sand = False` (the default) there is no force mode and no sander: the tool runs the
whole path `p2d_hover_mm` above the plate. Use it for every first test, on any UR arm, with
`p2d_use_track = False` when there is no track. The plate must lie within reach
(`p2d_check_path` tells): on a UR5 (reach 850 mm) a 1000 x 600 plate does not fit, 500 x 300
does. The travel height `p2d_safe_mm` must stay above the hover height plus the 30 mm landing
rise.

## 6. The track and the Mirka

The script reaches the track and the Mirka only through hook functions. As delivered the
track hooks simulate a track (a thread moves a variable at the commanded speed) and the
Mirka hooks only log.

### 6.1 Track hooks

`ur/plate2dxf_hooks_festo.script` holds the hooks for a Festo track that is driven by a URCap.
The URCap takes a text command per line on `localhost:59898`
(`Move|<position in 0.001 mm>|<speed %>|Variable|Absolute|false`) and answers with a status
byte when the move is done; the position is the Modbus signal `trackpos` (whole mm). A thread
sends the command and reads the answer, so the arm can move during a track move. The program
must run on (a copy of) the cell's installation, which has the URCap and the signals
`trackpos` and `Track_STS_1`.

For another track, write the same five functions for it.

`scripts/make_robot_program.py --track` writes `plate2dxf_sand.script` with these hooks swapped
in next to the program; put that file in BeforeStart. The hooks always come as a set (a mix
of real and simulated ones moves the arm against a track that does not move):

| Hook | Does |
|---|---|
| `p2d_track_start()` | check the URCap, its link to the drive and the load supply, and stop with the cause and the fix when one fails; enable the drive; when it is not homed, ask the operator and home it. Once, before the first scan |
| `p2d_track_move(x_mm, speed_mm_s)` | start the move and return at once |
| `p2d_track_ready()` | `True` when the URCap reported the move done and `trackpos` has stayed within `p2d_festo_tol_mm` (2) of the target for `p2d_festo_settle_s` (0.3 s): the answer may come before the track stops; a drive error stops the program |
| `p2d_trackpos()` | `trackpos`, mm |
| `p2d_track_lag()` | how old `trackpos` is. Not used since library version 4, where the track stands still while the arm sands; needed again when both move together |

- `p2d_track_start` raises the update rate of `trackpos` and `Track_STS_1` to 125 Hz for
  this program. Enable gets 15 s and homing 10 minutes (about 10 mm/s over the whole track); no
  answer stops the program.
- Speed is sent as a whole percentage of `p2d_festo_full_mm_s` (215 mm/s). That number is an
  estimate: time a move on your own track and correct it.

### 6.2 Where the track runs

No plane to teach and no `p2d_track_dir` to find out: the calibration finds the track.
Take the calibration shots at two or more track positions, with at least three poses at
one of them (the reference), for example four poses at one position and one each 300 to
400 mm to either side. In `poses.json` such a pose is `{"q": [six joints, deg], "track_mm": x}`;
the generated program moves the track there before the arm.

The calibration reply then says `track at <a> deg to the sheet, <s> mm per mm`. The angle
is how the sheets lie against the track; they may lie at any angle. The scale should read
1.000: more than 2 % off gives a warning, more than 10 % and the direction is not used (check
the position signal). Track positions less than 3 mm apart count as one position.

The path is planned with x along the track only for a program that takes its frame from
the PC (`p2d_load_table()`, as `make_robot_program.py` writes it): the library then tells the
PC so in `process(..., frame=1)`, takes the turned frame, and sets `p2d_track_ref_mm` and
`p2d_track_dir = 1`. A program with a taught plane (`p2d_table = Table`) gets its path in
the reference sheet's frame, so lay the sheet along the track for it. While sanding the
track parks once, with the middle of the path at the arm (`p2d_arm_x_mm`, where
`p2d_keep_wrist()` found the arm), and the arm sands the whole plate: park the arm over the
middle of the plate's width before that call. A plate too long for the arm's reach stops at
the path check. The DXF stays in the sheet frame.

A calibration without a track direction still works with the track standing where it was
during the calibration: `track()` gives that position with scale 0, and the path check stops
the program when the track stands more than 5 mm away from it. A scan shot at another track
position is refused (`ERROR the track stands at ...`).

A drive error, or a track move past its deadline, stops the program where the arm is while
it travels or scans. On or near the plate it first lifts the tool `p2d_safe_mm` straight up
(in the table frame) with the Mirka off.

### 6.3 Mirka

`ur/plate2dxf_hooks_mirka.script` drives a Mirka sander through the Mirka Controller URCap: its
daemon on `127.0.0.1:40464` over XML-RPC, `send_start_tool("")` and `send_stop_tool()`.
`make_robot_program.py --mirka` swaps the hooks in. The input and output numbers below are the
ones of the cell it ran on: set your own at the top of the file.

| Hook | Does |
|---|---|
| `p2d_mirka_on()` | dust extraction on (`Q_Afzuiging`, digital out 3), speed on `RPM_Mirka` (analog out 0, (rpm - 4000) / 6000, 6500 rpm), tool started; a refusal lifts off and stops |
| `p2d_mirka_off()` | tool stopped, dust extraction off; an unconfirmed stop gives a pop-up |

A thread stops the tool when the stop input (digital in 2) goes low. The program must run on
(a copy of) the cell's installation, where the URCap and its daemon are set up.

### 6.4 Stopping

What this script stops itself: every error pop-up of the script (`p2d_fail`) stops the
Mirka first, a stalled PC stops it from the watchdog thread, and the stop input stops it from
the guard thread.

Not stopped by the script: the Stop button, a protective stop, a runtime error (for example a
scan server that is gone). Then the program ends without running any more script, and the Mirka
and the track stop only if their URCaps do that by themselves. On the real cell the Mirka
stopped on Stop and on Pause (checked in the air). A protective stop was not tried, and neither
was the watchdog's call to the Mirka daemon while the main program hangs in its call to the PC
(URSim ran that with the logging hooks only).

Check the Mirka and the track on your own cell before sanding
([robot-guide.md](robot-guide.md) section 10). If one of them does not stop by itself, do not let
the program run unattended.

## 7. Simulator test

`scripts/ursim_b1.py` runs all of the above in URSim against the scan server with a
simulated camera, both without and with the (simulated) track, and compares the logged
tool path with the plan:

```
docker compose -f sim/ursim/docker-compose.yml up -d
python scripts/ursim_b1.py --shape holes --modes notrack track
python scripts/ursim_b1.py --shape holes --modes unreachable    # path check stops it
python scripts/ursim_b1.py --modes negative    # bad settings, a waypoint out of reach,
                                               # a track that does not arrive
```

On a UR5, start URSim with `ROBOT_MODEL=UR5` and add `--shape small --reach-y 0.45`.

The script runs the depth method by default (`--method markers` for the earlier flow): the
arm goes to the flange poses of the simulated camera, the table frame comes from the PC
(`p2d_load_table`), and one plate sweep gives the plate. In the track modes two of the six
poses stand 300 mm to either side of the reference, so the PC finds the track; `--sheet-deg`
turns the reference sheet away from the track. Mode `festo` swaps in the Festo hooks and
starts `sim/ursim/fake_festo.py` in the URSim container: the URCap's socket commands and
status bytes, and `trackpos` on the robot's Modbus server at `--festo-hz`.
`--festo-early-done` makes the drive answer a Move as soon as it is accepted, the worst case
for the real URCap.

```
python scripts/ursim_b1.py --shape holes --modes track festo --sheet-deg 30 --festo-hz 10
```

Measured on URSim 5.10.2 (UR10, 1000 x 600 plate with holes, 3 passes, hover, 100 mm/s): the tool
stays within 0.25 mm of the plan, keeps its speed (1st percentile 99.7 mm/s), and its longest
stop on the plate is 0.06 s. That run ended early on a blend radius under 1 mm, which URScript
refuses. The planner no longer makes those, and the real cell ran the repaired version, but the
**full set of simulator modes has not been run again since: do that first** before changing the
library.

`scripts/ursim_hover_test.py` loads a `.urp` with `plate2dxf_test_sim.script` into PolyScope and
plays it (marker method), so that PolyScope itself generates and runs the program.

Not covered by the simulator: the timing of a real track, force mode on a plate, the Mirka, and
the D435.
