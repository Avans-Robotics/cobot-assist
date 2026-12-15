# Contributing

## How a change gets into `main`

`main` is protected: nobody pushes to it. Every change goes through a pull request, the checks
must pass, and only the maintainers can merge it.

1. Make a branch (`fix/...`, `feature/...`), or fork the repository if you have no write access.
2. Make small commits with a message that says why.
3. Run the checks below and open a pull request. GitHub runs them again.

```bash
ruff check src tests scripts
python -m pytest                       # about 3 minutes; on a server: QT_QPA_PLATFORM=offscreen
```

## Agreements

- **New behaviour comes with a test.** There is no camera or robot in the test run, so tests
  use synthetic plates whose true shape is known (`plate2dxf.testing`).
- **Report measured numbers.** Say "outline within 2.1 mm on the simulated robot", not "should
  work". What has not run on the real thing is marked `UNVERIFIED`, in the code and the docs.
- **Changes to `ur/*.script` run in URSim first** (`scripts/ursim_b1.py`), then in hover mode on
  the arm, then on a scrap plate. Python tests do not execute URScript.
- **Raise `p2d_lib_version`** in `ur/plate2dxf_sand.script` and `LIB_VERSION` in
  `scripts/make_robot_program.py` when the two no longer work with an older copy of each
  other. PolyScope keeps its own copy of a script file, so old copies do turn up.
- **Nothing about a specific site in the repository**: no photos, robot backups, network
  addresses or customer names. `data/` and `private/` are ignored by git for that.
- The camera and the robot libraries are optional. Import `pyrealsense2` and `rtde_control` inside
  functions, never at the top of a module.

## Map of the code

The robot route, in the order the data flows:

| Step | Code |
|---|---|
| Print marker sheets | `cli/make_markers.py`, `calib/sheets.py` |
| Record scan poses | `plate2dxf-sweep teach`: `cli/sweep.py`, `cobot/robot.py` |
| Write the robot program | `scripts/make_robot_program.py`, with the library `ur/plate2dxf_sand.script` |
| Answer the robot | `cli/scan_server.py`, `cobot/server.py` |
| Take the shots | `capture/realsense.py` |
| Calibrate: camera on the flange, table in the robot base | `calib/solver.py`, `cobot/handeye.py` |
| Find the plate in the depth | `stitch/depth.py` |
| Outline and holes, DXF, STEP | `contour/`, `dxf/`, `step/` |
| Plan the sanding path | `cobot/coverage.py` |
| Track and sander | `ur/plate2dxf_hooks_festo.script`, `ur/plate2dxf_hooks_mirka.script` |

The photo tools: `diff/` (difference of two photos), `calib/aruco.py`, `pipeline.py`,
`stitch/sweep.py`, `review/` and `app/` (the GUI).

For tests and simulation: `testing/` (synthetic plates, simulated camera), `cobot/ursim.py`,
`sim/ursim/` (simulator and a fake track drive).

The processing only sees images (numpy arrays, BGR) and poses, never the camera or the robot.
Keep it that way: it is why everything can be tested at a desk.

## Numbers in the comments

Comments and docstrings name requirements (`R1.2`, see
[docs/requirements.md](docs/requirements.md)) and the phase in which something was built:

| Phase | What |
|---|---|
| 0 to 5 | photo pair to DXF: capture, difference, markers, contours, review |
| 6 | several marker sheets, several photos stitched |
| 7 | GUI |
| 8 | robot: scan server, URScript library, simulator |
| 9a, 9b, 9c | depth scan, linear track, sanding and the coverage path |

## License of your contribution

By contributing you agree that your work is published under the [AGPL v3](LICENSE), like the
rest of this repository.
